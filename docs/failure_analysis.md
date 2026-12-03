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

## Failures seen in the training runs

### SAC holds the T under the success bar (MM, MM-3 #4): not fixed yet

- **Symptom.** SAC, 3 seeds x 1M env steps (`sac_s0`, `sac_s1`, `sac_s2`, commit `8b38f55`,
  `configs/rl/sac.yaml`): 0/50 success for every seed at 1M (95% CI 0-7%), and no checkpoint
  above 1/50. Average max reward at 1M is 0.67 / 0.83 / 0.83, i.e. the best coverage in an episode
  is about 64-79%. The agent gets to its best coverage early and holds it: the mean reward per step
  is 0.95 of the episode's max, and episodes run the full 300 steps. Plot: `plots/sac_hover.png`
  (`scripts/plot_hover.py`).
- **First guess at the cause: the incentive.** The env pays up to 1 per step and ends the episode
  on success. With gamma = 0.99, holding about 80% coverage is worth about 80; finishing is worth
  about 1.
- **Fix tried: `env_success`.** Adds a success bonus of 1/(1-gamma) = 100. Same config, seeds and
  1M budget (`sac_env_success_s0..s2`, commit `48cf88e`). Plot: `plots/sac_env_success_hover.png`.
- **Before/after at 1M** (`python scripts/compare_shaping.py`):

  | seed | SAC success | `env_success` success | SAC avg max reward | `env_success` avg max reward | first training success (SAC / `env_success`) | first checkpoint that differs |
  |---|---|---|---|---|---|---|
  | 0 | 0/50 (0-7%) | 0/50 (0-7%) | 0.67 | 0.67 | never / never | none of 21 |
  | 1 | 0/50 (0-7%) | 0/50 (0-7%) | 0.83 | 0.86 | 629,744 / 629,744 | 650,000 |
  | 2 | 0/50 (0-7%) | 3/50 (2-16%) | 0.83 | 0.88 | 660,957 / 660,957 | 700,000 |
  | mean | 0.0% | 2.0% | 0.78 | 0.80 | | |

- **What it showed.** The bonus barely helped: mean success went from 0% to 2%, and seed 2's 3/50
  overlaps 0/50 within the intervals. The runs show why. The bonus is paid only on a success, and
  SAC rarely succeeds during training:
  - Seed 0 never succeeded in 1M training steps, so it never saw the bonus. All 21 of its
    evaluations match plain SAC's to float rounding: per episode, max rewards differ by at most
    6e-16 and summed rewards by at most 2e-12.
  - Seeds 1 and 2 first succeeded at the same training step as plain SAC, because the two runs
    are identical until then. Their evaluations differ from the next checkpoint on.
  - At most 3% (seed 1) and 8% (seed 2) of the last 100 training episodes succeeded
    (SB3's `rollout/success_rate`).
- **Cause, revised.** At 1M steps the incentive is not the bottleneck; reaching the bar during
  training is. SAC gets to 80-90% of the bar and rarely past it, so a change that only acts on a
  success has almost nothing to learn from. With the bonus, seeds 1 and 2 do get closer (median max
  reward 0.88; 17 and 15 of 50 episodes above 0.9, against 9 and 8 for plain SAC), but only 3 of
  150 test episodes cross the bar.
- **Next fixes to try** (both already planned): demos in every SAC batch (MM-5, #6), which show
  the agent high-coverage states from the start, and the reach/goal shaping arms (MM-6, #7), which
  pay for progress before the bar. The demos don't show a finish, though: none of the 25,444 demo
  transitions is a success (`next.success` is never true; the largest `next.reward` is 0.949, about
  90% coverage), so the success bonus can't come from them either. #43 lets `--demo-buffer` run
  with `--shaping env_success`.

### PPO doesn't learn in 5M env steps (MM, MM-4 #5): not fixed

- **Symptom.** PPO, 3 seeds x 5M env steps (`ppo_s0..s2`, commit `7691ee7`,
  `configs/rl/ppo.yaml`): 0/50 success at every checkpoint, and average max reward at 5M of 0.058 /
  0.093 / 0.061, where the untrained policy starts at 0.060. At 5M, 22-24 of the 50 test episodes
  never score any reward, the same as the untrained policy (24). Plot: `plots/ppo_exploration.png`
  (`scripts/plot_exploration.py`).
- **Cause (hypothesis).** The env's reward is 0 until the T overlaps the goal, and PPO's
  exploration dies before it gets there: the policy's action spread (`train/std`) falls from 0.60
  to 0.04 / 0.10 / 0.05 over the run, with no entropy bonus (`ent_coef: 0.0`). SAC, which tunes its
  entropy (`ent_coef: auto`), reaches about 80% coverage on the same reward.
- **Checked first: not an evaluation bug.** For `ppo_reach_goal_s0`'s final model on seeds
  1000-1009, the shared evaluator and the training env give the same returns (17.9 both).
- **Fix tried: `reach_goal` shaping**, which pays every step for the agent nearing the T and the T
  nearing the goal (`ppo_reach_goal_s0..s2`, same commit, config, seeds and budget):

  | seed | PPO success | `reach_goal` success | PPO avg max reward | `reach_goal` avg max reward | first training success (PPO / `reach_goal`) |
  |---|---|---|---|---|---|
  | 0 | 0/50 (0-7%) | 0/50 (0-7%) | 0.06 | 0.06 | never / never |
  | 1 | 0/50 (0-7%) | 0/50 (0-7%) | 0.09 | 0.06 | never / never |
  | 2 | 0/50 (0-7%) | 0/50 (0-7%) | 0.06 | 0.06 | never / never |
  | mean | 0.0% | 0.0% | 0.07 | 0.06 | |

  (`python scripts/compare_shaping.py --base ppo --variant ppo_reach_goal`.)
- **What it showed.** No change at test time, and the action spread fell faster (to 0.02). So a
  denser reward alone doesn't keep PPO exploring here; the hypothesis about the missing signal
  isn't confirmed. Its training curve did rise (`rollout/ep_rew_mean` 24 to 41), but that was the
  shaped return, logged by a second Monitor that SB3's `make_vec_env` adds (fixed in #44).
- **Next fixes to try** (only if D3 keeps PPO; it is fourth in the cut order): an entropy bonus,
  or BC initialisation (`--algo ppo --bc-init`), which starts PPO from a policy that already moves
  the T.

### BC→SAC loses the BC policy (MM, MM-5 #6): not fixed

- **Symptom.** BC→SAC, 3 seeds x 1M env steps (`hybrid_bc_sac_f1.00_s0..s2`, commit `7691ee7`,
  `configs/hybrid.yaml`): BC alone scores 2/50, 3/50 and 3/50 (average max reward 0.452 / 0.379 /
  0.355), better than any final pure-SAC run. Within 50k steps of RL every seed falls to about
  0.05 and stays there to 1M, with 0/50 at every checkpoint after step 0. Plot:
  `plots/hybrids_exploration.png`.
- **"BC alone" is not ZP's BC baseline.** Here it is SAC's own actor trained by BC (MSE on its
  squashed Gaussian mean plus a small likelihood term, `bc_pretrain_sb3`) on all 206 demos for 20k
  steps. ZP's `pushtbench.bc` MLP (tanh output, MSE), with the same demos, steps, batch size and
  learning rate, scored 7/50 (average max reward 0.507) at seed 0 (#33). They are different
  networks and their 95% intervals overlap, so it isn't a bug; ZP's imitation write-up (ZP-8, #25)
  explains the difference.
- **First cause found: the entropy weight runs away during the warmup.** The actor is frozen for the
  first 20k env steps while the critic learns (`critic_warmup_steps`). BC leaves the actor with a
  narrow spread, below SAC's target entropy, and a frozen actor can't widen it, so SAC's automatic
  tuning keeps raising the weight: from about 1.4 to a peak of 352 / 372 / 412 at 20k steps, with
  the critic loss peaking at 0.3M-1.8M. Training success, 13-50% during the warmup, is 0 after 100k.
- **Fix tried: hold the weight during the warmup** (#47). Checked with single-seed 60k-step runs
  (20 test episodes, scratch outputs, not results):

  | variant (seed 0) | entropy weight at 18k steps | critic loss, max over the first 60k | test avg max reward |
  |---|---|---|---|
  | as run (`hybrid_bc_sac_f1.00_s0`) | 210 | 694,500 | 0.452 at 0, 0.056 at 50k, 0.066 at 100k |
  | weight held at 1.0 (#47), 60k-step check | 1.0 | 132 | 0.470 at 0, 0.060 at 30k, 0.079 at 60k |
  | weight held, starting at 0.02, 60k-step check | 0.02 | 17 | 0.470 at 0, 0.086 at 30k, 0.069 at 60k |
  | weight held, plus demos in every batch, 60k-step check | 1.0 | 164 | 0.470 at 0, 0.090 at 30k, 0.113 at 60k |

- **What it showed.** Holding the weight removes the blowup but not the drift: in every variant the
  actor leaves the BC policy as soon as it is unfrozen. So the cause is the actor following a
  critic that has only seen 20k steps of the BC policy's own data, not the entropy term alone.
- **Next fix to try:** a BC term in SAC's actor loss (as in TD3+BC), which keeps the actor near the
  demos until the critic is good enough. Not planned unless D3 keeps this hybrid; SAC with demos in
  every batch (no BC init) already works better.

## Watch list for the training runs

Things the setup makes likely. Check each one; keep the ones that happen.

| Watch for | Why it might happen | How to spot it | Fix to try |
|---|---|---|---|
| RL hovers near the goal and never crosses 95% (**seen in SAC**, see above; `env_success` alone did not fix it) | The env pays up to 1 per step and ends the episode on success. With gamma = 0.99, hovering at 94% is worth ~94 forever, finishing is worth 1. Finishing is *penalised* | `avg_max_reward` near 0.9-1.0 while success stays low; long episodes | the `env_success` variant: a terminal bonus of 1/(1-gamma) |
| Seeds that never learn (**seen in PPO, all 3 seeds**, see above) | the reward is 0 until the T overlaps the goal; random pushing rarely gets it there | flat 0 success and `avg_max_reward` for one seed while others rise | report it (that's why there are 3 seeds); shaping arms |
| Reward hacking under shaping (not seen in MM-6: env coverage rose with `reach` and `reach_goal`) | the reach term pays for being near the T, not for pushing it | shaped return rises, env success doesn't; GIF shows the agent hugging the T | lower `reach_weight`; the bandit should drop that arm |
| BC-initialised SAC forgets the demos (**seen**, see above; the critic warmup didn't prevent it) | a random critic drags the actor off the BC policy in the first updates | success at step 0 (BC alone) higher than after 50k steps | `critic_warmup_steps` (actor frozen); raise it if needed |
| BC averages two ways around the T | MSE regression on multimodal demos | BC agent drives into the T's corner; Diffusion Policy goes around | that's the point of Diffusion Policy; show both GIFs |
| Small-demo imitation overfits | same number of gradient steps for 21 demos as for 206 = 10x the epochs | success at the 25% checkpoint higher than at 100% | report the per-checkpoint curve; don't tune steps on test seeds |
| UCB spreads the budget evenly (not seen in MM-6: 11-14 of 20 pulls on one arm) | the bonus is larger than the score gaps | pulls per arm in `plots/ucb_vs_even.png` near 5/5/5/5 | lower `c` (tests show the trade-off) |
| UCB starves the best arm (not seen in MM-6: it chose the even split's best arm in all 3 seeds) | a slow starter scores low on its first pull | best arm (by the even split) pulled once | raise `c`, or `value: last` (already default) |

## Per-method notes

### Diffusion Policy
- Most common failure:
- Why (from the GIF):

### ACT
- Most common failure:
- Why:

### SAC
- Most common failure: pushes the T to about 64-84% coverage early in the episode and holds it
  there; 0/50 at 1M for all 3 seeds, 3/150 test episodes with the success bonus.
- Why: it rarely reaches the bar during training, so neither the env reward nor the success bonus
  teaches it the last few percent (entry above). GIF: TODO(measure), `scripts/make_gifs.py`.

### PPO
- Most common failure: never moves the T onto the goal; 0/50 at every checkpoint for all 3
  seeds, with and without `reach_goal` shaping.
- Why: its exploration collapses (action spread 0.60 to 0.02-0.10) before it finds the reward
  (entry above). GIF: TODO(measure), `scripts/make_gifs.py`.

### Hybrid
- Most common failure: BC→SAC drops the BC policy within 50k steps and ends below an
  untrained policy; SAC with demos in every batch learns faster than SAC but still holds the T
  under the bar (0-2/50 at 1M).
- Why: an actor that follows a critic trained on little data (entry above); the demos hold no
  successful transition. GIF: TODO(measure), `scripts/make_gifs.py`.
