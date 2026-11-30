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
