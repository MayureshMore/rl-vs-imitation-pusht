# Lab notebook

Newest entries at the top. Write problems down while they happen, not afterwards: they become the
"What failed and how I fixed it" section and the interview stories.

## Setup record

| Item | Value |
|---|---|
| LeRobot | 0.4.4 (PyPI) |
| gym-pusht | 0.1.8 |
| Stable-Baselines3 / Gymnasium | 2.9.2 / 1.4.0 |
| torch | 2.10.0 |
| Python | 3.10 (conda env `pusht`) |
| Laptop | Apple M3 Max, 14 cores (RL on CPU, 2 torch threads per run) |
| Imitation GPU | |
| W&B project | rl-vs-imitation-pusht |
| Demo subsets | configs/il/demo_subsets.json (seed 0): 21 / 52 / 103 / 206 episodes, nested |

## Log

### 2026-12-01, hybrids (driver: MM)
- **What I did:** the two hybrids (MM-5, #6), 3 seeds each, all 206 demos:
  `scripts/run_seeds.sh bc_sac train_rl --algo sac --bc-init --wandb offline` and
  `scripts/run_seeds.sh sac_demos train_rl --algo sac --demo-buffer --wandb offline`, at commit
  `7691ee7` (`main`), `configs/rl/sac.yaml` and `configs/hybrid.yaml` unchanged. Run IDs
  `hybrid_bc_sac_f1.00_s0..s2` and `sac_demo_buffer_f1.00_s0..s2`; rows in `runs/hybrid/results`.
- **Timing:** 6 processes in parallel, 11:49 to about 14:20. Train hours 2.39 / 2.41 / 2.38 (BC→SAC,
  including 42 s of BC each) and 2.46 / 2.45 / 2.47 (demo buffer); CPU time 2.42 / 2.42 / 2.40 and
  2.47 / 2.46 / 2.49 CPU-hours. Load average 3.1 at the start.
- **Result at 1M env steps** (50 test episodes):

  | | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | SAC + demos in every batch: success | 0/50 | 1/50 | 2/50 |
  | SAC + demos in every batch: avg max reward | 0.881 | 0.887 | 0.860 |
  | BC→SAC: success (BC alone, at step 0) | 0/50 (2/50) | 0/50 (3/50) | 0/50 (3/50) |
  | BC→SAC: avg max reward (BC alone) | 0.052 (0.452) | 0.053 (0.379) | 0.052 (0.355) |
  | plain SAC: avg max reward (success 0/50) | 0.666 | 0.832 | 0.835 |

- **Finding: demos in every batch make SAC learn faster, not finish.** Mean average max reward at
  equal env steps, demo buffer vs plain SAC: 0.597 vs 0.220 at 200k, 0.809 vs 0.497 at 400k, 0.876
  vs 0.778 at 1M, for the same train hours. It passes plain SAC's 1M level before 400k. Its best
  checkpoints reach 8 / 4 / 6% success, but at 1M it is still 0-2/50: the demos hold no successful
  transition (entry above), so they show high coverage, not a finish.
- **Finding: BC→SAC loses the BC policy.** BC alone does better than any final pure-SAC run (2-3/50,
  0.36-0.45), but after RL every seed ends at 0.05, below the untrained policy (0.06). The entropy
  weight ran away while the actor was frozen (peak 352 / 372 / 412 at 20k steps, critic loss peaks
  0.3M-1.8M). Plot: `plots/hybrids_exploration.png` (`scripts/plot_exploration.py --tag
  train/ent_coef --logy`). Failure entry in `docs/failure_analysis.md`.
- **Fix tried (checks, not results):** single-seed 60k-step BC→SAC runs, 20 test episodes, outputs in
  a scratch folder. Holding the weight during the warmup (#47) stops the blowup (critic loss peaks
  at 132, not 694,500), but the actor still drifts once unfrozen (test coverage 0.47 at step 0,
  0.06 at 30k). Starting the weight at 0.02, or adding demos to every batch, drifts the same way
  (0.09 and 0.09 at 30k).

### 2026-12-01, UCB vs even split (driver: MM)
- **What I did:** the reward-shaping bandit (MM-6, #7), 3 seeds per mode:
  `scripts/run_seeds.sh ucb run_ucb --mode ucb --wandb offline` and the same with `even`, at commit
  `7691ee7` (`main`), `configs/ucb.yaml` unchanged: 4 SAC arms (`env`, `env_success`, `reach`,
  `reach_goal`), 1M env steps shared, 50k per pull (20 pulls), scored on 20 validation episodes
  by average max reward, `c = 0.5`. Run IDs `ucb_s0..s2`, `even_s0..s2`; each arm's test row is
  `<run_id>_<arm>`. Rows and `ucb_log.csv` outside the repo (`runs/ucb/results`).
- **Timing:** 6 processes in parallel, 09:40 to about 11:48. Train hours over all arms 2.08 / 2.11
  / 2.12 (UCB) and 2.00 / 2.07 / 2.00 (even); CPU time 2.12 / 2.15 / 2.16 and 2.07 / 2.13 / 2.07
  CPU-hours. Load average 3.6 at the start, 7.6 five minutes in.
- **Load differs from the SAC timing:** these train hours come from 6 runs in parallel (load average
  7.6), while SAC's (2026-11-30) come from 3 in parallel, the setup `docs/eval_protocol.md` asks
  for (load average 1.8-2.8 at the start, 5.9 once a VM was running). The protocol times RL on an
  otherwise idle machine, and this run wasn't. The equal-compute comparison (SP-5, SP-8) must say
  the load differed wherever it puts UCB's train hours next to SAC's. Env steps (1M per run) don't
  depend on load.
- **Result** (test, 50 episodes; each method is its selected arm, charged the whole 1M budget):

  | | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | UCB: selected arm | `reach_goal` | `reach` | `reach_goal` |
  | UCB: success | 0/50 | 3/50 | 1/50 |
  | UCB: avg max reward | 0.725 | 0.901 | 0.894 |
  | even: selected arm | `reach_goal` | `reach` | `reach_goal` |
  | even: success | 0/50 | 0/50 | 0/50 |
  | even: avg max reward | 0.450 | 0.732 | 0.594 |
  | plain SAC at 1M: avg max reward (success 0/50) | 0.666 | 0.832 | 0.835 |

- **Finding: UCB finds the shaping arm and spends the budget there.** It gave 11, 14 and 14 of its
  20 pulls to one arm, always a shaping one, and its best arm matched the even split's final
  validation score after 65% of the budget (`scripts/plot_results.py`, `plots/ucb_vs_even.png`).
- **Finding: the shaping arms learn faster than plain SAC.** In the even split, after 250k steps
  each, the better shaping arm reaches 0.450 / 0.732 / 0.594 against 0.135 / 0.366 / 0.228 for the
  `env` arm. UCB's chosen arms, after 550k-700k of their own steps, beat plain SAC at the same step
  count and seed: 0.725 vs 0.520 (seed 0, 550k), 0.901 vs 0.747 (seed 1, 700k), 0.894 vs 0.829
  (seed 2, 700k). Success still stays at 0-3/50: shaping gets SAC closer to the bar, not over it.

### 2026-12-01, PPO (driver: MM)
- **What I did:** PPO, 3 seeds x 5M env steps (MM-4, #5):
  `PYTHON="/usr/bin/time -l <python>" scripts/run_seeds.sh ppo train_rl --algo ppo --wandb offline`
  at commit `7691ee7` (`main`), `configs/rl/ppo.yaml` unchanged (8 envs, eval every 250k), run
  IDs `ppo_s0..s2`. Rows outside the repo (`runs/ppo/results`) until SP-7 and SP-2 land. W&B
  offline.
- **Timing:** 08:24 to about 09:00. 0.54 / 0.56 / 0.54 train hours; whole process 0.58 / 0.60 /
  0.58 h. CPU time (user + sys, `/usr/bin/time -l`): 0.61 / 0.62 / 0.60 CPU-hours, about one core
  per seed. Load average 2.68 at the start, 4.4-6.8 when sampled during the run (a short smoke test
  and test runs shared the machine).
- **Result:** 0/50 at every checkpoint for all three seeds. Average max reward at 5M is 0.058 /
  0.093 / 0.061, where the untrained policy starts at 0.060; the best checkpoint reaches 0.133.
- **Finding: PPO stops exploring before it finds the reward.** At 5M, 22-24 of the 50 test episodes
  never score any reward (the untrained policy: 24), and the median episode max reward is
  0.000-0.003, so the reward is almost always 0.
  The policy's action spread (`train/std`) falls from 0.60 to 0.04 / 0.10 / 0.05 over the run
  (`ent_coef` is 0). Plot: `plots/ppo_exploration.png` (`scripts/plot_exploration.py`).
- **Fix tried: `reach_goal` shaping** (potential terms for the agent nearing the T and the T nearing
  the goal, plus the success bonus), same commit, config and seeds, run IDs
  `ppo_reach_goal_s0..s2`, 09:01 to about 09:41. 0.62 train hours each; 0.68 CPU-hours each. No
  change: 0/50 everywhere, average max reward 0.063 / 0.056 / 0.060 at 5M, and the spread falls
  further, to 0.02. Failure entry in `docs/failure_analysis.md`.
- **Checked on the way:** for `ppo_reach_goal_s0`'s final model on test seeds 1000-1009, the shared
  evaluator and the training env give the same returns (17.9 both), so evaluation isn't the
  problem. The training curve's `rollout/ep_rew_mean` (24 to 41) is the shaped return: SB3's
  `make_vec_env` adds a second Monitor outside the shaping wrapper. Fixed in #44.
- **Next:** no more PPO runs for now. PPO is fourth in the cut order; D3 decides. Ideas if it stays:
  an entropy bonus, or BC initialisation (`--algo ppo --bc-init` exists).

### 2026-12-01 (driver: MM)
- **Finding: the demo buffer holds no successful transitions.** In `lerobot/pusht_keypoints`,
  `next.success` is false for every frame, and the largest `next.reward` is 0.949 (about 90%
  coverage). `load_demo_transitions` gives 25,444 transitions from the 206 demos, 0 of them done.
  The 7 demos that end above 95% (2026-11-29 entry) only get there in the simulator replay of
  their final action. That step is not in the buffer (the last frame of each episode has no
  recorded next state), and the dataset's own reward never reaches 1. So demos in every batch
  (MM-5) show the agent high-coverage states, not a finish, and a success bonus never applies to
  them.
- **What I did:** `--demo-buffer` now runs with `--shaping env_success` (#43); the demo rewards go
  through `envs.demo_rewards`. Variants with potential terms stay refused for the demo buffer.
- **Started:** PPO, 3 seeds x 5M env steps (MM-4, #5), on branch `mm/exp/ppo-seeds` at `main`
  (`7691ee7`), 08:24.

### 2026-11-30, `env_success` (driver: MM)
- **What I did:** SAC with the `env_success` success bonus, 3 seeds x 1M env steps:
  `PYTHON="/usr/bin/time -l <python>" scripts/run_seeds.sh sac_env_success train_rl --algo sac --shaping env_success --wandb offline`
  at commit `48cf88e` (tag `runs/sac-env-success`), `configs/rl/sac.yaml` unchanged, run IDs
  `sac_env_success_s0..s2`. Rows and per-episode files sit next to the SAC ones, outside the repo,
  until SP-7 and SP-2 land. W&B offline, not synced.
- **Timing:** started 13:34, all three done at 16:01. 2.41 / 2.35 / 2.41 train hours (wall-clock,
  evaluation excluded); whole process 2.45 / 2.40 / 2.46 h. Load average 2.66 at the start; load
  during the run was not sampled.
- **CPU time** (`/usr/bin/time -l`, end of `outputs/logs/sac_env_success_s*.log`, whole process
  including the 21 evaluations): 2.38 / 2.31 / 2.38 CPU-hours (user + sys), 7.07 for the three
  seeds. Each process averaged 0.97 of a core: about one core per seed, despite 2 torch threads.
  2.01 of the 7.07 hours are sys time; not looked into. Plain SAC's CPU-hours stay TODO(measure): the code
  path is the same, but those runs weren't timed this way.
- **Result:** at 1M, 0/50, 0/50 and 3/50 (95% CI 2-16%); mean 2% against plain SAC's 0%. Average
  max reward 0.67 / 0.86 / 0.88 against 0.67 / 0.83 / 0.83.
- **Finding: the success bonus barely helps, because SAC rarely succeeds in training.**
  `scripts/compare_shaping.py` checks each seed against plain SAC. Seed 0 never succeeded in
  training, so it never saw the bonus, and its 21 evaluations match plain SAC to float rounding.
  Seeds 1 and 2 first succeeded at the same steps as plain SAC (629,744 and 660,957) and only
  differ from the next checkpoint on. So at 1M the bottleneck is reaching the bar during training,
  not the incentive once there. Full entry with before/after numbers: `docs/failure_analysis.md`.
  ![env_success hover check](plots/sac_env_success_hover.png)
- **Found on the way:** the demo buffer's rewards come from the dataset (`next.reward`), so
  `--demo-buffer` gets no shaping terms. Fix before MM-5 combines demos with `env_success`.
- **D1:** the revisit condition in D1 is met: `env_success` stays near 0% while average max reward
  is still rising for seeds 1 and 2 (0.80 to 0.86 and 0.80 to 0.88 over the last 300k steps).
  Decision: keep 1M, no rerun (`docs/decisions.md`, "D1 revisited").

### 2026-11-30 (driver: MM)
- **What I did:** SAC, 3 seeds x 1M env steps (MM-2, #3):
  `scripts/run_seeds.sh sac train_rl --algo sac --wandb offline` at commit `8b38f55` (tag `runs/sac`),
  `configs/rl/sac.yaml` unchanged, run IDs `sac_s0`, `sac_s1`, `sac_s2`. Until SP-7 and SP-2 fix
  the results format, the rows and per-episode files are kept outside the repo
  (`PUSHTBENCH_RESULTS`). The W&B runs are offline and not synced yet.
- **Timing (D1):** Apple M3 Max, 3 seeds in parallel, 2 torch threads each. 2.41 / 2.43 / 2.47
  train hours to 1M (wall-clock, evaluation excluded); started 10:57, all three done at 13:29.
  The first 50k steps took 5.1 min (10k of them without gradient updates), later 50k blocks took a
  median of 7.3-7.7 min. Machine load: at the start only desktop apps were running (load average
  1.8-2.8); from about 11:00 a virtual machine used about 1 core (load average 5.9 at 11:03).
  Each seed's process used about 0.93 of a core when sampled at 11:03. CPU-hours over the whole
  run: TODO(measure); the `env_success` runs below record them.
- **Result:** at 1M, success is 0/50 for all three seeds (95% CI 0-7%), and no checkpoint ever
  reached more than 1/50. Average max reward at 1M is 0.67 / 0.83 / 0.83. Seeds 0 and 1 are still
  rising; seed 2 has been flat since 700k.
- **Finding: SAC hovers under the success bar, as predicted (MM-3, #4).** See
  `plots/sac_hover.png` (`scripts/plot_hover.py`). At 1M, seeds 1 and 2 reach a median max reward
  of 0.84 / 0.83 (about 80% coverage), and 9 and 8 of their 50 episodes pass 0.9. None reaches 1.0.
  Seed 0 stops lower (median 0.68). The mean reward per step is 0.95 of the episode's max: the
  agent reaches its best coverage early and holds the T there for the rest of the 300 steps.
  ![SAC hover check](plots/sac_hover.png)
- **Cause (hypothesis, under test):** the env pays up to 1 per step and ends the episode on
  success. With gamma = 0.99, holding about 80% coverage is worth about 80, while finishing is
  worth about 1. More steps can raise coverage but do not change that incentive.
- **Decision:** D1 keeps SAC at 1M steps per seed (`docs/decisions.md`).
- **Next:** `env_success` (adds a success bonus of 1/(1-gamma) = 100), 3 seeds x 1M, with CPU time
  logged. If success rises, the incentive was the cause; this becomes the failure/fix entry in
  `docs/failure_analysis.md` with before/after numbers.

### 2026-11-29 (driver: MM)
- **What I did:** set up the repo, the env wrappers, the shared evaluation and every training entry
  point; smoke-tested each one end to end (SAC, PPO, the BC and demo-buffer hybrids, BC, UCB and
  even split, LeRobot training of Diffusion Policy and ACT on a demo subset, checkpoint scoring).
- **Finding: the demos rarely meet the env's own success bar.** Replaying all 206 demos from their
  first frame reproduces the stored keypoints to < 1 px, and `next.reward` equals the env reward
  exactly. But after each demo's final action only 7/206 (3.4%) cover more than 95% of the goal
  (median 0.897). The pretrained Diffusion Policy is reported at 65.4%. `scripts/check_demos.py`.
- **Problem:** `reset_to_state` with a demo's pose put the T up to 90 px off (median 45 px).
  **Cause:** position is set before the angle and pymunk rotates about the centre of gravity.
  **Fix:** `reset_to_keypoints` solves for the position to pass → 0.000 px.
- **Problem:** shapely `TopologyException` computing coverage from dataset keypoints.
  **Cause:** float32 rounding on the edge the T's two rectangles share. **Fix:** intersect
  rectangle by rectangle (identical to the env's coverage).
- **Problem:** LeRobot 0.4.4 crashed training Diffusion Policy on 21 demos:
  `IndexError: Invalid key: 15714 is out of bounds for size 2436`. ACT trained fine.
  **Cause:** `EpisodeAwareSampler` (only used by policies with `drop_n_last_frames`) yields indices
  into the full dataset while only the subset's frames are loaded.
  **Fix:** `pushtbench/lerobot_train.py` maps them through the dataset's own
  `_absolute_to_relative_idx`. Trained on 2,436 frames / 21 episodes as expected, resume works.
- **Problem:** torchcodec couldn't load (no system FFmpeg on macOS). **Fix:** `pyav` video backend
  by default (what the pretrained model used).
- **Problem:** two SDL2 copies loaded (opencv-python from gym-pusht + pygame). **Fix:** keep only
  `opencv-python-headless`.
- **Decision:** UCB `c = 0.5`, not 1. In simulation with 20 pulls and 0.1 gaps between arms, c = 1
  gives the best arm ~6/20 pulls (even split = 5) and c = 0.2 sometimes starves it (1/20).
- **Decision:** bandit arm score = max coverage on validation seeds (success can be 0% for every
  arm early on); test seeds are only used for reporting.
- **Prediction to check:** the env pays up to 1 per step and ends the episode on success, so with
  gamma = 0.99, SAC/PPO may learn to hover just under 95% instead of finishing. The `env_success`
  arm adds a 1/(1-gamma) success bonus.
- **Next:** `scripts/eval_pretrained.sh`, then start the SAC and PPO seeds.

### YYYY-MM-DD
- **What I did:**
- **Problem:** (symptom, which run/seed, link)
- **Fix / decision:**
- **Next:**
