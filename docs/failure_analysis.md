# Failure analysis

Fill this in from the runs. It feeds the README's "What failed and how I fixed it" section and the
interview answers. For every entry: symptom (with the plot or W&B link), cause, fix, before/after
numbers.

## Failures seen while building the pipeline

| Symptom | Cause | Fix |
|---|---|---|
| Resetting the env to a demo's first frame put the T up to 90 px (median 45 px) from where the demo had it | gym-pusht's `reset_to_state` sets position, then angle; pymunk rotates about the centre of gravity | `reset_to_keypoints` solves for the position to pass: 0.000 px error, and full demo replays match to < 1 px |
| Shapely `TopologyException` computing coverage from dataset keypoints | float32 rounding makes the T's two rectangles, which share an edge, an invalid MultiPolygon | intersect rectangle by rectangle; matches the env's coverage to 1e-16 |
| macOS warnings about two SDL2 copies, which "may cause … mysterious crashes" | `opencv-python` (from gym-pusht) and `opencv-python-headless` (from LeRobot) both install `cv2` | keep only the headless build |
| The pretrained Diffusion Policy wouldn't load in LeRobot 0.4 | checkpoint predates the processor pipeline files | migrate once (`scripts/eval_pretrained.sh`) |

## Watch list for the training runs

Things the setup makes likely. Check each one; keep the ones that happen.

| Watch for | Why it might happen | How to spot it | Fix to try |
|---|---|---|---|
| RL hovers near the goal and never crosses 95% | The env pays up to 1 per step and ends the episode on success. With gamma = 0.99, hovering at 94% is worth ~94 forever, finishing is worth 1. Finishing is *penalised* | `avg_max_reward` near 0.9-1.0 while success stays low; long episodes | the `env_success` variant: a terminal bonus of 1/(1-gamma) |
| Seeds that never learn | the reward is 0 until the T overlaps the goal; random pushing rarely gets it there | flat 0 success and `avg_max_reward` for one seed while others rise | report it (that's why there are 3 seeds); shaping arms |
| Reward hacking under shaping | the reach term pays for being near the T, not for pushing it | shaped return rises, env success doesn't; GIF shows the agent hugging the T | lower `reach_weight`; the bandit should drop that arm |
| BC-initialised SAC forgets the demos | a random critic drags the actor off the BC policy in the first updates | success at step 0 (BC alone) higher than after 50k steps | `critic_warmup_steps` (actor frozen); raise it if needed |
| BC averages two ways around the T | MSE regression on multimodal demos | BC agent drives into the T's corner; Diffusion Policy goes around | that's the point of Diffusion Policy; show both GIFs |
| Small-demo imitation overfits | same number of gradient steps for 21 demos as for 206 = 10x the epochs | success at the 25% checkpoint higher than at 100% | report the per-checkpoint curve; don't tune steps on test seeds |
| UCB spreads the budget evenly | the bonus is larger than the score gaps | pulls per arm in `plots/ucb_vs_even.png` near 5/5/5/5 | lower `c` (tests show the trade-off) |
| UCB starves the best arm | a slow starter scores low on its first pull | best arm (by the even split) pulled once | raise `c`, or `value: last` (already default) |

## Per-method notes

### Diffusion Policy
- Most common failure:
- Why (from the GIF):

### ACT
- Most common failure:
- Why:

### SAC
- Most common failure:
- Why:

### PPO
- Most common failure:
- Why:

### Hybrid
- Most common failure:
- Why:
