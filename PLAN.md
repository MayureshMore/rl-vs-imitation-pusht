# Command checklist: weeks 6-8

The team plan (milestones, owners, interfaces, issues) is [docs/plan.md](docs/plan.md). This file is
only the list of commands to run, in order. Each step belongs to its workstream owner there.

Commit at least 3 times a week, so the history shows the work over time. Log problems in
NOTES.md the day they happen.

## Week 6: set up and reproduce baselines
- [x] Env wrappers (keypoint obs for SB3), shared evaluation, demo loader, training entry points
- [x] `pytest -q` passes; every entry point smoke-tested end to end
- [ ] `wandb login`; set the W&B project link in the README
- [ ] `python scripts/check_demos.py` and read [docs/demo_data.md](docs/demo_data.md): know the numbers by heart
- [ ] `scripts/eval_pretrained.sh cuda` on the Colab GPU (`mps` works here but is slow: 100
      denoising passes per 8-step action chunk).
      Reproduced if 50-episode success lands in ~52-78% (model card: 65.4% over 500 episodes).
      Optional: cross-check with `lerobot-eval` on the same seeds (command in the script)
- [ ] `python -m pushtbench.evaluate --policy random --method random --family baseline` (floor for the plots)
- [ ] Colab: run the timing cell in [the notebook](notebooks/train_il_colab.ipynb); choose `STEPS`
      so 5 runs fit the GPU quota; write the s/step and GPU in NOTES.md

## Week 7: main experiments
Close the VM and other training jobs first: train hours are wall-clock.
- [ ] SAC, 3 seeds: `scripts/run_seeds.sh sac train_rl --algo sac`. Read `train-min` at the
      first 50k-step eval line in `outputs/logs/sac_s0.log` and extrapolate to 1M steps; if it's
      far over budget, lower `total_timesteps` in configs/rl/sac.yaml for all seeds alike
- [ ] PPO, 3 seeds: `scripts/run_seeds.sh ppo train_rl --algo ppo`
- [ ] Diffusion Policy at 10 / 25 / 50 / 100% of the demos (notebook, same `STEPS` for all)
- [ ] ACT at 100% (notebook)
- [ ] Optional: `diffusion_keypoints` at 100%: separates images vs state from IL vs RL
- [ ] `python scripts/eval_il.py --all` on the GPU; bring `results/` back; commit
- [ ] Mid-week check: `python scripts/plot_results.py`. Any seed flat at 0? Any run where
      `avg_max_reward` is high but success low (hovering under 95%)? Log it in NOTES.md

## Week 8: hybrid and write-up
- [ ] BC baseline: `python -m pushtbench.bc --demo-frac 1.0 --seed 0` (and 0.10 for the low-data point)
- [ ] Hybrid 1, BC → SAC: `scripts/run_seeds.sh bc_sac train_rl --algo sac --bc-init`
- [ ] Hybrid 2, demos in every SAC batch: `scripts/run_seeds.sh sac_demos train_rl --algo sac --demo-buffer`
- [ ] Optional: BC → PPO (`--algo ppo --bc-init`), both together (`--bc-init --demo-buffer`), fewer demos (`--demo-frac 0.10`)
- [ ] Does a hybrid beat both pure methods for the same compute? Compare at equal env steps and
      equal train hours in the summary table
- [ ] Optional, UCB: `scripts/run_seeds.sh ucb run_ucb --mode ucb` and `scripts/run_seeds.sh even run_ucb --mode even`
      (each = one SAC run's budget split over 4 arms)
- [ ] `python scripts/plot_results.py`; paste `results/SUMMARY.md` into the README
- [ ] `python scripts/make_gifs.py` (IL methods on the GPU); one sentence per failure
- [ ] Fill [docs/failure_analysis.md](docs/failure_analysis.md), then the README's "What failed" section
- [ ] README headline with real numbers; every X in the resume bullets and [interview prep](docs/interview_prep.md)
- [ ] Push to github.com/MayureshMore/rl-vs-imitation-pusht; check the README renders (plots, GIFs, links)

## Resume bullets (replace every X)
- Compared imitation learning (Diffusion Policy, ACT) with reinforcement learning (SAC, PPO; 3 seeds
  each) on the Push-T manipulation task using LeRobot and Stable-Baselines3 with a shared
  50-episode evaluation.
- Found that Diffusion Policy reached X% success with X demos while SAC needed X M environment steps
  for X%; behaviour cloning + RL fine-tuning reached X% with X% less compute.
- Applied UCB bandit allocation (from my published RL research) to choose among 4 reward-shaping
  variants, reaching X% success with X% of the training budget.
