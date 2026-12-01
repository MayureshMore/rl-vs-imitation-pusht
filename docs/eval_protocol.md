# Evaluation protocol

Every number in this repo comes from one function, `pushtbench.evaluate.run_episodes`.

## Episodes

| | |
|---|---|
| Environment | `gym_pusht/PushT-v0`, unmodified, 300-step limit (same as LeRobot's `PushtEnv`) |
| Episodes | 50 |
| Seeds | episode *k* is reset with seed `1000 + k` (seeds 1000-1049), the same seeds as `lerobot-eval --seed=1000` |
| Policy randomness | torch, numpy and `random` are reseeded with the episode seed, so Diffusion Policy's sampling is repeatable |
| Success | the env's own `is_success` flag (coverage of the goal > 95%) at any step; the env ends the episode there |
| Also reported | average sum of env rewards, average max reward (max of `clip(coverage / 0.95, 0, 1)`), average episode length |

Shaped rewards never reach the evaluator: it always runs the raw env.

Validation seeds `5000 + k` are used for anything that makes a choice (the bandit). The test seeds
are only ever used for reporting.

## Uncertainty

With 50 episodes a success rate has a 95% Wilson interval of roughly ±13 points around 50-65%
(for example 33/50 = 66% gives 52-78%). Differences smaller than that between single runs are not
evidence. The plots draw these intervals; RL curves also show the spread across 3 seeds.

## What counts as data and compute

| Quantity | Definition |
|---|---|
| Demos | human demo episodes used for training, out of 206 (nested subsets: 21, 52, 103, 206) |
| Env steps | environment steps the method collected for training (evaluation steps not counted) |
| Train hours | wall-clock training time on the named hardware; evaluation time is excluded. RL: CPU (M3 Max, 2 torch threads per run). Imitation: the Colab/Kaggle GPU in `results/il_runs.csv` |
| Hybrid compute | BC pretraining time + RL time; demos and env steps are both reported |
| Cost | train hours x the hourly rate for the hardware class (`cpu`, `cuda`, `mps`) in `configs/cost_rates.yaml`; the team agrees the rates and records their source in `docs/decisions.md`. `TODO(rate)` until then |

Wall-clock on different hardware isn't directly comparable, so the table names the hardware next
to every number, and env steps / demos are the hardware-free measures.

Wall-clock is also only meaningful on an otherwise idle machine: with a VM or other training jobs
running, the same SAC run can take several times longer. Run the timed RL jobs (3 seeds in
parallel, 2 threads each = 6 of 14 cores) with nothing else heavy running, and note the machine
state in NOTES.md.

## Which checkpoint is reported

The summary table uses each run's final checkpoint. Taking the best checkpoint by test-seed
success would be picking on the test set; it is shown next to it only for reference.

## Fairness notes

* **Observation.** Diffusion Policy and ACT see a 96x96 image plus the agent position (as in the
  pretrained model and the LeRobot recipe). RL and BC see the T's 8 corners plus the agent
  position, which is easier. `diffusion_keypoints` (Diffusion Policy on the keypoint dataset)
  separates "images vs state" from "imitation vs RL".
* **Same task.** All methods use the same env, the same success flag and the same 300-step limit.
* **Same demos.** `lerobot/pusht` and `lerobot/pusht_keypoints` are the same 206 episodes, and every
  method that uses demos picks them from the same nested subsets.
* **Normalisation stats.** LeRobot normalises with statistics of the full dataset even when
  training on a subset. That leaks the range of the full data into small-subset runs; it affects
  all imitation runs equally.
