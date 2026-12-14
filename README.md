# RL vs imitation learning on Push-T

<!-- Replace with the Diffusion Policy success GIF from media/gifs/ once it exists. -->
![Diffusion Policy pushing the T onto the target](media/gifs/diffusion_success.gif)

A team of 3 compared learning from human demos (Diffusion Policy) with learning by trial and
error (SAC, 3 seeds) on one simulated manipulation task, Push-T, with both methods seeing the same
state observations, and measured success rate, data needed and compute. Extras added by the lead:
Diffusion Policy and ACT on images, PPO, behaviour cloning followed by RL fine-tuning, SAC with
demos mixed into every batch, and a UCB bandit over reward-shaping variants. Every method is scored
by the same 50-episode evaluation on the same seeds.

| Workstream | Owner |
|---|---|
| RL: Push-T wrapper for Stable-Baselines3, SAC (+ PPO, hybrids, UCB); project lead | Mayuresh More (MM) |
| Imitation: Diffusion Policy at several demo fractions (+ ACT, BC) | Zeel Patel (ZP) |
| Shared evaluation, compute and cost accounting, results pipeline and plots | Shradha Pujari (SP) |

Who did what, PR by PR: [CONTRIBUTIONS.md](CONTRIBUTIONS.md). Plan and interfaces: [docs/plan.md](docs/plan.md).
How the code fits together (diagram, data flow, modules): [ARCHITECTURE.md](ARCHITECTURE.md).

**Headline (same keypoint observations):** with **TODO(measure)** demos, Diffusion Policy reached
**TODO(measure)%** success (**TODO(measure)** GPU-hours); SAC needed **TODO(measure) M** environment
steps (**TODO(measure)** CPU-hours) to reach **TODO(measure)%**.

| | Link |
|---|---|
| Training curves (every run) | _W&B project link_ |
| Results table | [results/SUMMARY.md](results/SUMMARY.md) |
| Every evaluation, one file per run | [results/evals/](results/evals) |
| Per-episode results | [results/eval_details/](results/eval_details) |
| How the evaluation works | [docs/eval_protocol.md](docs/eval_protocol.md) |

## Results

<!-- Paste the table from results/SUMMARY.md (python scripts/plot_results.py). -->

| Method | Data | Final success (mean ± sd) | Env steps | Compute |
|---|---|---|---|---|
| Diffusion Policy (keypoints) | 21 / 52 / 103 / 206 demos | TODO(measure) | 0 | TODO(measure) GPU-h each |
| SAC, 3 seeds | 0 demos | TODO(measure) | 1 M | TODO(measure) CPU-h each |
| Pretrained Diffusion Policy, keypoints (LeRobot) | 206 demos | TODO(measure) (its eval_info: 71.0% over 500 eps) | 0 | – |
| Pretrained Diffusion Policy, images (LeRobot) | 206 demos | TODO(measure) (model card: 65.4% over 500 eps) | 0 | – |
| Extras: Diffusion and ACT on images, PPO, BC → SAC, SAC + demo batches | | TODO(measure) | | |

![Success vs number of demos](plots/il_success_vs_demos.png)
![Success vs environment steps](plots/rl_success_vs_steps.png)

### Spending the budget with UCB

Four reward-shaping variants as bandit arms, each with its own SAC learner. UCB1 (the context-free
form of the LinUCB rule in MM's SDN paper) moves the 1 M-step budget towards the variant that keeps
scoring best on validation seeds; the baseline splits it evenly.

**Result:** TODO(measure).

![UCB vs even split](plots/ucb_vs_even.png)

## Rollouts

<!-- python scripts/make_gifs.py prints this table; add one sentence per failure. -->

| Method | Success | Failure | Why it failed |
|---|---|---|---|
| Diffusion Policy | | | |
| ACT | | | |
| SAC | | | |
| PPO | | | |
| BC → SAC | | | |

## What failed and how I fixed it

Each entry names the workstream owner who hit it. Setting up (MM; details in
[docs/failure_analysis.md](docs/failure_analysis.md)):

- **Training on a subset of demos crashed LeRobot.** With `--dataset.episodes`, LeRobot 0.4.4 loads
  only those frames but its episode-aware sampler (used by Diffusion Policy) still yields indices
  into the full dataset: `IndexError: Invalid key: 15714 is out of bounds for size 2436`. The fix wraps
  `lerobot-train` ([pushtbench/lerobot_train.py](pushtbench/lerobot_train.py)) to map the sampler's
  indices through the dataset's own absolute-to-relative index table.
- **Resetting to a demo state put the T in the wrong place.** gym-pusht's `reset_to_state` sets the
  position, then the angle, and pymunk rotates about the centre of gravity, so the T landed up to
  90 px off. Solving for the position to pass made every demo replay match the dataset to < 1 px.

Training runs:

<!-- 3-5 sentences each: unstable runs, reward hacking, seeds that never learned. Symptom ->
cause -> fix -> before/after number. Start from the watch list in docs/failure_analysis.md. -->

## What's in the demos

The 206 human demos replay exactly in the simulator, and their stored reward is the env's reward,
so they can seed an RL replay buffer as they are. But by the env's own success flag (> 95% of the
goal covered), only **7 of 206 demos (3.4%) succeed**. People stopped at about 90% coverage
(median 0.897). The pretrained Diffusion Policy is reported at 65.4% success, well above its
teachers. Details and the check script: [docs/demo_data.md](docs/demo_data.md).

## Setup

**Task.** Push-T ([gym-pusht](https://github.com/huggingface/gym-pusht)): a circular agent pushes
a T-shaped block onto a fixed target. Success = more than 95% of the target covered; episodes end
there or after 300 steps (30 s at 10 Hz).

**Methods.**

| Method | Learns from | Observation | Where |
|---|---|---|---|
| Diffusion Policy | 10-100% of the 206 demos (`lerobot/pusht`) | 96×96 image + agent position | GPU (LeRobot) |
| ACT | 100% of the demos | image + agent position | GPU (LeRobot) |
| Diffusion Policy, keypoints (control) | 100% of the demos (`lerobot/pusht_keypoints`) | T corners + agent position | GPU (LeRobot) |
| Behaviour cloning (MLP, MSE) | 10-100% of the demos | T corners + agent position | CPU |
| SAC, PPO | the env's reward | T corners + agent position | CPU (Stable-Baselines3) |
| BC → SAC / PPO fine-tune | demos, then reward | T corners + agent position | CPU |
| SAC + demo batches | demos and reward together | T corners + agent position | CPU |

The core comparison uses the same keypoint observations for both sides (`lerobot/pusht_keypoints`
for Diffusion Policy). The image runs are extras, reported separately.

**Evaluation.** 50 episodes, seeds 1000-1049 (the same as `lerobot-eval --seed=1000`), the env's
own success flag, plus average reward and episode length. 95% Wilson intervals on every success
rate; with 50 episodes they are about ±13 points. Compute is wall-clock training time with
evaluation excluded, next to the hardware it ran on. Full protocol:
[docs/eval_protocol.md](docs/eval_protocol.md).

## Tech stack

| Layer | Tools |
|---|---|
| Simulator | gym-pusht 0.1.8 (pymunk physics), Gymnasium 1.4.0 |
| Imitation | LeRobot 0.4.4 (Diffusion Policy, ACT), PyTorch 2.10.0 |
| RL | Stable-Baselines3 2.9.2 (SAC, PPO) |
| Data | Hugging Face datasets `lerobot/pusht`, `lerobot/pusht_keypoints` (read only) |
| Results | pandas, matplotlib, imageio, shapely; Weights & Biases for training curves |
| Quality | pytest, ruff, gitleaks via pre-commit; GitHub Actions CI |
| Compute | Laptop CPU for RL and evaluation; Colab / Kaggle GPU for imitation |

## Local setup

1. **Clone** and enter the repo:
   `git clone https://github.com/MayureshMore/rl-vs-imitation-pusht.git && cd rl-vs-imitation-pusht`
2. **Create the env** (Python 3.10, installs this repo in editable mode):
   `conda env create -f environment.yml && conda activate pusht`
3. **Keep only headless OpenCV** (avoids a double-SDL crash on macOS; why: [docs/setup.md](docs/setup.md)):
   `pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python-headless==4.12.0.88`
4. **Secrets:** `cp .env.example .env` and fill in `WANDB_API_KEY` (and `HF_TOKEN` if needed). `.env` is git-ignored.
5. **Hooks:** `pip install pre-commit && pre-commit install`
6. **Check:** `pytest -q` (about 10 s) and `pre-commit run --all-files`.

GPU training runs from [notebooks/train_il_colab.ipynb](notebooks/train_il_colab.ipynb) instead.

## Reproduce

```bash
python scripts/check_demos.py                 # demo/simulator checks -> results/demo_check.json

# Week 6: reproduce the pretrained Diffusion Policy before training anything
scripts/eval_pretrained.sh mps                # or cuda / cpu

# Week 7: RL on the laptop, 3 seeds in parallel
scripts/run_seeds.sh sac train_rl --algo sac
scripts/run_seeds.sh ppo train_rl --algo ppo
# Week 7: imitation on a GPU -> notebooks/train_il_colab.ipynb (runs scripts/train_il.sh + eval_il.py)

# Week 8: hybrids and the bandit
scripts/run_seeds.sh bc_sac train_rl --algo sac --bc-init
scripts/run_seeds.sh sac_demos train_rl --algo sac --demo-buffer
scripts/run_seeds.sh ucb run_ucb --mode ucb
scripts/run_seeds.sh even run_ucb --mode even

python scripts/plot_results.py                # plots/ + results/SUMMARY.md
python scripts/make_gifs.py                   # media/gifs/ + the rollout table
```

Versions: LeRobot 0.4.4, gym-pusht 0.1.8, Stable-Baselines3 2.9.2, Gymnasium 1.4.0, torch 2.10.0.

## How a change lands

```mermaid
flowchart LR
    A["Issue"] --> B["Branch<br/>initials/type/desc"]
    B --> C["Commits<br/>pre-commit runs"]
    C --> D["PR from template"]
    D --> E["CI: lint + tests"]
    E --> F["1 review from another<br/>workstream (CODEOWNERS)"]
    F --> G["Rebase and merge<br/>into main"]
```

| Step | What happens | Where it is set |
|---|---|---|
| Branch | `<initials>/<type>/<short-desc>`, e.g. `sp/feat/provenance-columns`; never commit to `main` | [CLAUDE.md](CLAUDE.md) section 3 |
| Commit | Conventional Commits (`feat`, `fix`, `exp`, `docs`, ...), author = who did the work | [CLAUDE.md](CLAUDE.md) section 4 |
| Pre-commit | gitleaks secret scan, ruff lint + format, YAML/JSON checks, large-file guard (2 MB) | [.pre-commit-config.yaml](.pre-commit-config.yaml) |
| PR | What / why / how tested / results (run IDs, `results/` paths), under ~400 lines; checklist covers CONTRIBUTIONS, decisions and docs | [.github/pull_request_template.md](.github/pull_request_template.md) |
| CI | Same pre-commit hooks on all files, then `pytest -q` on CPU torch with W&B disabled | [.github/workflows/ci.yml](.github/workflows/ci.yml) |
| Review | Reviewer requested by file owner; must be a different workstream | [.github/CODEOWNERS](.github/CODEOWNERS) |
| Merge | `main` is protected: CI green, 1 approval, rebase-merge so every commit keeps its author | GitHub branch protection |

**Docs stay current:** a PR that adds a feature, a module, a script or a results file updates
this README and [ARCHITECTURE.md](ARCHITECTURE.md) in the same PR. The Docs check
([.github/workflows/docs.yml](.github/workflows/docs.yml)) fails a PR that changes `pushtbench/`
or `scripts/` without touching either file, unless its description says `Docs not needed: <reason>`.

## Repo layout

| Path | What it is |
|---|---|
| [pushtbench/evaluate.py](pushtbench/evaluate.py) | The shared evaluation: every number comes from here |
| [pushtbench/envs.py](pushtbench/envs.py) | Push-T wrappers for SB3, coverage from keypoints, exact reset to a demo state, reward-shaping variants |
| [pushtbench/policies.py](pushtbench/policies.py) | Adapters so SB3, BC and LeRobot policies plug into the same evaluation |
| [pushtbench/demos.py](pushtbench/demos.py) | Demos as RL transitions / BC pairs; fixed nested demo subsets |
| [pushtbench/train_rl.py](pushtbench/train_rl.py) | SAC / PPO and the hybrids (`--bc-init`, `--demo-buffer`) |
| [pushtbench/rl.py](pushtbench/rl.py) | Periodic evaluation callback, actor freezing, BC into SB3 actors, demo-mixing replay buffer |
| [pushtbench/bc.py](pushtbench/bc.py) | Plain behaviour cloning baseline |
| [pushtbench/ucb.py](pushtbench/ucb.py), [run_ucb.py](pushtbench/run_ucb.py) | UCB1 budget allocation over reward-shaping arms, and the even-split baseline |
| [pushtbench/lerobot_train.py](pushtbench/lerobot_train.py) | `lerobot-train` with the demo-subset fix |
| [scripts/](scripts) | Training wrappers, the pretrained reproduction, demo checks, plots, GIFs |
| [configs/](configs) | SAC / PPO / hybrid / bandit settings; the demo subsets |
| [notebooks/train_il_colab.ipynb](notebooks/train_il_colab.ipynb) | GPU runs for Diffusion Policy and ACT |
| [results/](results) | `evals/<run_id>.csv` (one row per evaluation), `il_runs.csv` (GPU hours), `ucb_log.csv`, per-episode JSON |
| [tests/](tests) | pytest suite, including the frozen workstream interfaces (`test_interfaces.py`) |
| [.github/](.github) | CI workflow, PR template, CODEOWNERS |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System diagram, data flow, modules and how they interact |
| [docs/](docs) | Setup, evaluation protocol, demo-data checks, failure analysis, interview prep |
| [NOTES.md](NOTES.md) | Lab notebook by date |
| [PLAN.md](PLAN.md) | Week-by-week checklist |
