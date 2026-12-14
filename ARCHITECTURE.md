# Architecture

How the pieces of this repo fit together. For the frozen function signatures, see
[docs/plan.md, section 2](docs/plan.md#2-interfaces-between-the-workstreams); for the evaluation
rules, [docs/eval_protocol.md](docs/eval_protocol.md).

**One idea holds it together:** every method, however it was trained, is wrapped in the same
policy adapter and scored by the same evaluator, which writes the same results files. Plots and
README tables are generated from those files only.

## 1. The big picture

```mermaid
flowchart LR
    subgraph DATA["Inputs"]
        HF["HF datasets<br/>lerobot/pusht (images)<br/>lerobot/pusht_keypoints"]
        SIM["gym-pusht simulator"]
        CFG["configs/<br/>rl/, hybrid.yaml, ucb.yaml,<br/>il/demo_subsets.json"]
    end

    subgraph TRAIN["Training (one workstream each)"]
        direction TB
        IL["Imitation (ZP)<br/>train_il.sh → lerobot_train.py<br/>Diffusion Policy, ACT · bc.py"]
        RL["RL (MM)<br/>train_rl.py + rl.py<br/>SAC, PPO, BC→RL, demo buffer"]
        UCB["Bandit (MM)<br/>run_ucb.py + ucb.py"]
    end

    CKPT[("outputs/<br/>checkpoints<br/>(git-ignored)")]

    subgraph EVAL["Shared evaluation (SP)"]
        direction TB
        POL["policies.py<br/>SB3Policy · LeRobotPolicy ·<br/>BCPolicy · RandomPolicy"]
        EV["evaluate.py<br/>50 episodes, seeds 1000–1049"]
        RES["results.py<br/>CSV rows, Wilson CI,<br/>provenance"]
    end

    subgraph OUT["Outputs"]
        CSV[("results/evals/&lt;run_id&gt;.csv<br/>results/eval_details/*.json")]
        PLOT["plot_results.py<br/>make_gifs.py"]
        DOCS["plots/ · media/gifs/<br/>results/SUMMARY.md → README"]
    end

    HF --> IL
    HF -->|demos.py| RL
    SIM --> RL
    SIM --> UCB
    CFG --> IL & RL & UCB
    IL --> CKPT
    RL --> CKPT
    UCB --> CKPT
    RL -.->|PeriodicEval during training| EV
    UCB -.->|final test of every arm| EV
    CKPT -->|eval_il.py / pusht-eval| POL
    POL --> EV --> RES --> CSV
    SIM --> EV
    CSV --> PLOT --> DOCS
    TRACK["tracking.py → W&B"]
    RL & IL -.-> TRACK
```

Solid arrows = data flow. Dotted = called during training. `envs.py` sits under everything that
touches the simulator, so it is not drawn as its own box.

## 2. Data flow, step by step

1. **Demos in.** `demos.py` reads `lerobot/pusht_keypoints` and serves it two ways: BC pairs
   `(obs, action)` and RL transitions `(obs, action, next_obs, reward, done)`. Fixed, nested demo
   subsets (10/25/50/100%) come from `configs/il/demo_subsets.json`.
2. **Same observation space.** `envs.py` turns gym-pusht keypoints into one 18-number vector
   (8 T corners + agent position, scaled to [-1, 1]). Demos and RL use exactly this vector, which
   is what makes the core IL-vs-RL comparison fair.
3. **Train.** Each workstream trains in its own way (table in section 3) and saves checkpoints
   under `outputs/`.
4. **Wrap.** `policies.py` loads any checkpoint into an object with `obs`, `reset()` and
   `act(raw_obs)`. All normalisation lives inside the adapter, so the evaluator never changes.
5. **Score.** `evaluate.py` runs the 50-episode test protocol on the *unmodified* env, using the
   env's own success flag. Shaped rewards never reach it.
6. **Record.** `results.py` appends one row per evaluation to `results/evals/<run_id>.csv`
   (one file per run, so branches never conflict) with commit SHA, config, dataset revision and
   W&B run ID.
7. **Report.** `scripts/plot_results.py` reads every CSV and writes the plots and
   `results/SUMMARY.md`; `scripts/make_gifs.py` writes rollout GIFs. Nobody types numbers by hand.

## 3. Core modules

| Module | Owner | Job | Talks to |
|---|---|---|---|
| `pushtbench/envs.py` | MM | Env factories, obs/action scaling, coverage, exact reset to a demo state, reward shaping | gym-pusht; used by everyone |
| `pushtbench/rl.py` | MM | SB3 model builder, `PeriodicEval` callback, BC pretraining of actors, demo-mixing replay buffer | envs, demos, evaluate |
| `pushtbench/train_rl.py` | MM | CLI for SAC / PPO and the hybrids (`--bc-init`, `--demo-buffer`) | rl, results, tracking |
| `pushtbench/ucb.py`, `run_ucb.py` | MM | UCB1 over 4 reward-shaping arms vs an even split, on validation seeds | rl, evaluate, `results/ucb_log.csv` |
| `pushtbench/demos.py` | ZP | Demo loading, nested subsets | HF datasets, configs/il |
| `pushtbench/bc.py` | ZP | MLP behaviour-cloning baseline | demos |
| `pushtbench/lerobot_train.py` | ZP | `lerobot-train` with the demo-subset sampler fix | LeRobot |
| `scripts/train_il.sh`, `eval_il.py` | ZP | GPU training sessions (logs hours to `results/il_runs.csv`), then scoring every checkpoint | lerobot_train, evaluate |
| `pushtbench/policies.py` | SP | Policy adapters, `load_policy()` | SB3, LeRobot, bc |
| `pushtbench/evaluate.py` | SP | The one evaluator; `pusht-eval` CLI | envs, policies, results |
| `pushtbench/results.py` | SP | Results paths, CSV append, Wilson interval, git SHA, stopwatch | filesystem |
| `pushtbench/tracking.py` | SP | W&B init / log / finish | W&B |
| `scripts/plot_results.py`, `make_gifs.py` | SP | Plots, summary table, rollout GIFs | results/, policies |

## 4. How the workstreams interact

```mermaid
sequenceDiagram
    participant ZP as Imitation (ZP)
    participant MM as RL (MM)
    participant SP as Evaluation (SP)
    participant R as results/

    ZP->>MM: demos.py: BC pairs + RL transitions (for hybrids)
    MM->>SP: envs.py: make_raw_env, obs/action scaling
    MM->>SP: checkpoint → SB3Policy
    ZP->>SP: checkpoint → LeRobotPolicy / BCPolicy
    SP->>R: evaluate_and_log() → evals/<run_id>.csv
    R->>SP: load_evals() → plots, SUMMARY.md
```

These handoffs are frozen interfaces, pinned by `tests/test_interfaces.py` in CI. Changing one
needs a PR reviewed by every workstream that uses it, with `docs/plan.md` section 2 and the test
updated in the same PR.

## 5. Where things run

| Work | Hardware | Entry point |
|---|---|---|
| RL, BC, hybrids, bandit, evaluation | Laptop CPU, seeds in parallel | `scripts/run_seeds.sh` |
| Diffusion Policy, ACT | GPU (Colab / Kaggle) | `notebooks/train_il_colab.ipynb` |
| Lint, secret scan, tests | GitHub Actions | `.github/workflows/ci.yml` |
| Docs-in-step check | GitHub Actions | `.github/workflows/docs.yml` |

## 6. Keeping this file true

Update this file in the same PR when a module is added, removed or renamed, when an arrow in the
diagram changes (a new data source, results file or caller), or when an interface in
`docs/plan.md` section 2 changes. The PR template has a checkbox for it, and the Docs check
(`.github/workflows/docs.yml`) fails a PR that changes `pushtbench/` or `scripts/` without
touching this file or the README, unless its description says `Docs not needed: <reason>`.
