# What's in the Push-T demos

Checked with `python scripts/check_demos.py` (writes `results/demo_check.json`).

| Check | Result |
|---|---|
| Episodes / frames | 206 / 25,650 at 10 Hz; episode length 49-246 frames, median 122 |
| Replay each demo's actions from its first frame | all 206 match the recorded keypoints within 1 px (median error 0.0000 px) while the T moves a median of 194 px |
| `next.reward` vs the env reward `clip(coverage(t+1)/0.95, 0, 1)` | identical (max difference 0.0) |
| `next.success` flags in the dataset | 0 |
| Coverage after each demo's final action | median 0.897; **7 of 206 demos (3.4%) end above 95%** |

## What follows from this

* The keypoint demos are the simulator's own state, and their rewards are the env's reward. So
  they can go straight into an RL replay buffer, which the `--demo-buffer` hybrid does.
* By the env's success flag, the human demos almost never "succeed": people stopped when the T
  looked aligned, around 90% coverage. The pretrained Diffusion Policy is reported at 65.4%
  success, far above the demos. Hypothesis: the policy keeps making small corrections for up to
  300 steps, while the human stopped early. Checked below (SP-12): mostly true, but the policy
  rarely needs more than the longest demo's 246 steps.
* Behaviour cloning copies demos that end at ~90% coverage, so plain BC can reach high
  `avg_max_reward` and still low success. Watch both numbers.

## Why the policy beats its demos (SP-12, #24)

`python scripts/demos_vs_rollouts.py results/eval_details/<run>.json` writes
`results/demos_vs_rollouts.json`. Each demo is replayed from its first frame and the env's
coverage is read after every action. The env ends an episode at its first success, so a successful
rollout's length is the number of steps it needed. "Cut at N" counts only the successes reached by
step N.

Rollouts so far: LeRobot's pretrained `lerobot/diffusion_pusht_keypoints` (all 206 demos,
keypoints), our 50-episode protocol on CPU, from commit `b54ef12`
(`results/eval_details/pretrained_diffusion_keypoints__final.json`). Our own SP-11 checkpoints
(#12) go through the same command once they're trained.

| | n | success | cut at 122 (median demo) | cut at 246 (longest demo) | median success step |
|---|---|---|---|---|---|
| Demos | 206 | 3.4% | 1.0% | 3.4% | 147 |
| Pretrained Diffusion (keypoints) | 50 | 80.0% [95% CI 67-89] | 14.0% | 76.0% | 174.5 |

What this says:

* The policy needs more time than people gave it. Its median success comes at step 174.5, while
  the median demo stops at 122. Cut at 122 steps, it would succeed 14% of the time, not 80%.
* It doesn't need much more than the longest demo: 38 of its 40 successes come within 246 steps.
  So "corrections for up to 300 steps" overstates it; the human demos are just short.
* Where the demos end isn't something the policy can learn: they have no "stop" action, and the
  env keeps the episode running. The policy copies how people push, not when they stopped, and
  keeps nudging until coverage crosses 95% and the env ends the episode. The demos already get
  close (median max reward 0.944, i.e. about 90% coverage), so the last few percent come from the
  extra steps.
* Not checked here: whether the policy is also more precise per step than the demos. That would
  need coverage after every step of the rollouts, which `results/eval_details/` doesn't store.
