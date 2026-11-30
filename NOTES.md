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

### 2026-11-30 (driver: MM)
- **What I did:** SAC, 3 seeds x 1M env steps (MM-2, #3):
  `scripts/run_seeds.sh sac train_rl --algo sac --wandb offline` at commit `8b38f55`,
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
