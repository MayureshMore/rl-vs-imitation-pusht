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
  300 steps, while the human stopped early. That is a hypothesis to check by watching the GIFs and
  comparing episode lengths, not a measured result.
* Behaviour cloning copies demos that end at ~90% coverage, so plain BC can reach high
  `avg_max_reward` and still low success. Watch both numbers.
