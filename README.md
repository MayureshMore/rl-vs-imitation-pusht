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

**Result:** UCB found a shaping arm (`reach` or `reach_goal`) in every seed and spent most of the
budget on it; its best arm matched the even split's final validation score with TODO(measure)% of
the budget (`results/SUMMARY.md`). On the test seeds the selected arm got closer to the bar than the
even split's, but success stayed low for both (TODO(measure)): shaping gets SAC closer to the bar,
not over it. Details: NOTES.md, 2026-12-01.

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

Training runs (RL, MM; every number below comes from the scripts named in
[docs/failure_analysis.md](docs/failure_analysis.md), where each entry has its table and plot):

- **SAC holds the T just under the success bar.** Three seeds of 1M env steps end at 0/50 each,
  with an average max reward of 0.67 / 0.83 / 0.83: SAC pushes the T most of the way early and then
  holds it. My first guess was the incentive (with gamma = 0.99, hovering at 80% coverage is worth
  about 80 and finishing about 1), so I added a success bonus of 1/(1-gamma). Mean success went from
  0% to 2%, because SAC rarely succeeds during training and the bonus only pays on a success: one
  seed never succeeded in 1M steps and its runs matched plain SAC to float rounding. So the
  bottleneck is reaching the bar, not the incentive; not fixed.
- **PPO never found the reward.** Three seeds of 5M env steps stay at 0/50, and their test coverage
  stays where the untrained policy starts (average max reward 0.06). Its action spread falls from
  0.60 to 0.04-0.10 with no entropy bonus, before the T reaches the goal in most episodes. Shaping
  that pays for progress every step (`reach_goal`) changed nothing; not fixed.
- **BC then SAC threw away the BC policy.** BC alone scores 2-3/50, better than any final plain-SAC
  run; within 50k steps of SAC every seed falls to 0.05. "BC alone" here is SAC's own actor trained
  by BC, a different network from ZP's BC baseline (`pushtbench.bc`); ZP's imitation write-up
  (ZP-8) explains the difference. While the actor was frozen for the critic
  warmup, SAC's automatic entropy tuning raised its weight from about 1.4 to 350-410 and the critic
  loss exploded. Holding the weight during the warmup stops the blowup (critic loss peak 694,500
  down to 132) but not the drift; the next fix to try is a BC term in the actor's loss.
- **The training curves showed the wrong return.** With reward shaping, PPO's `rollout/ep_rew_mean`
  rose from 24 to 41 while the test return stayed at 17.9. The evaluator gave exactly the training
  env's returns, so the bug was in the logging: SB3's `make_vec_env` adds a second Monitor outside
  the shaping wrapper, which logged the shaped return. Building the vector env without it fixed the
  log; a test checks that training itself is unchanged, step for step.

## What's in the demos

The 206 human demos replay exactly in the simulator, and their stored reward is the env's reward,
so they can seed an RL replay buffer as they are. But by the env's own success flag (> 95% of the
goal covered), only **7 of 206 demos (3.4%) succeed**. People stopped at about 90% coverage
(median 0.897). The pretrained Diffusion Policy is reported at 65.4% success, well above its
teachers. Details and the check script: [docs/demo_data.md](docs/demo_data.md).

The demos also never show a finish to an RL agent: in `lerobot/pusht_keypoints`, `next.success`
is never true and the largest step reward is 0.949, so none of the 25,444 demo transitions is a
success (the 7 demos above cross the bar only on their final action, which has no recorded next
state). Putting demos in every SAC batch made SAC reach its own 1M-step coverage before 400k steps,
but not finish more often (MM, NOTES.md 2026-12-01).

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

## Reproduce

```bash
conda env create -f environment.yml && conda activate pusht   # then the OpenCV step in docs/setup.md
pytest -q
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
| [docs/](docs) | Setup, evaluation protocol, demo-data checks, failure analysis, interview prep |
| [NOTES.md](NOTES.md) | Lab notebook by date |
| [PLAN.md](PLAN.md) | Week-by-week checklist |
