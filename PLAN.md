# Command checklist

The team plan (owners, weeks, priorities, issues) is [docs/plan.md](docs/plan.md). This file is
only the commands to run, in order, tagged with the owner from that plan. Weeks count from the P5
start.

Commit at least 3 times a week, so the history shows the work over time. Log problems in
NOTES.md the day they happen.

## Done before the split (MM)
- [x] Env wrappers (keypoint obs for SB3), shared evaluation, demo loader, training entry points
- [x] `pytest -q` passes; every entry point smoke-tested end to end

## W0: onboarding
- [ ] All: `conda env create -f environment.yml && conda activate pusht`, then `pytest -q`
- [ ] ZP: `python scripts/check_demos.py`; read [docs/demo_data.md](docs/demo_data.md) (ZP-1)
- [ ] Each person: `wandb login` with their own account

## W1: baselines and plumbing
Close the VM and other training jobs before RL runs: train hours are wall-clock.
- [ ] MM: `scripts/run_seeds.sh sac train_rl --algo sac` on an idle machine; read `train-min` at the
      first 50k-step eval line in `outputs/logs/sac_s0.log` and extrapolate. If it's far over the
      budget, stop, lower `total_timesteps` in configs/rl/sac.yaml and restart all seeds alike (D1)
- [ ] SP: Colab timing cell in [the notebook](notebooks/train_il_colab.ipynb); choose `STEPS` (D2);
      s/step and GPU in NOTES.md (SP-10)
- [ ] SP: `scripts/eval_pretrained.sh cuda` on the Colab GPU. Reproduced if 50-episode success
      lands in ~52-78% (model card: 65.4% over 500 episodes)
- [ ] SP: `python -m pushtbench.evaluate --policy random --method random --family baseline` (floor)
- [ ] SP: `lerobot-eval` on the same 50 seeds with the pretrained model (command in
      scripts/eval_pretrained.sh); compare per episode

## W2: core comparison
- [ ] MM: SAC seeds finish (started in W1)
- [ ] MM: `scripts/run_seeds.sh ppo train_rl --algo ppo` (P1)
- [ ] SP: Diffusion Policy on keypoints at 10 / 25 / 100% (50% if D2 allows), same `STEPS` for all
      (notebook); `python scripts/eval_il.py --all` on the GPU; bring `results/` back; commit (SP-11)
- [ ] ZP: `python -m pushtbench.bc --demo-frac <frac> --seed <seed>` for the same fractions, seeds
      0, 1 and 2 (P1)
- [ ] SP: `python scripts/plot_results.py`. Any seed flat at 0? Any run where `avg_max_reward` is
      high but success low (hovering under 95%)? Write it up for D3

## W3: extras and write-up
- [ ] MM: `scripts/run_seeds.sh bc_sac train_rl --algo sac --bc-init` (P1)
- [ ] MM: `scripts/run_seeds.sh sac_demos train_rl --algo sac --demo-buffer` (P1)
- [ ] MM: `scripts/run_seeds.sh ucb run_ucb --mode ucb` and `scripts/run_seeds.sh even run_ucb --mode even` (P1)
- [ ] ZP: Diffusion Policy on images at the same fractions; ACT on 100% (P2, only if D3 allows)
- [ ] SP: compare every method at equal env steps and equal train hours (SP-8)
- [ ] SP: `python scripts/plot_results.py`; paste `results/SUMMARY.md` into the README
- [ ] ZP (the Diffusion GIFs from SP's shared checkpoints, on the GPU): `python scripts/make_gifs.py`
- [ ] Each person: own README section, "What failed" entries, resume bullets, interview answers
      (docs/plan.md section 7)
- [ ] MM: README headline with real numbers; check the README renders (plots, GIFs, links)

## MM's resume bullet templates (from the project brief; replace every X from `results/`)
ZP and SP write their own from what CONTRIBUTIONS.md credits them with (docs/plan.md section 7).
- Compared imitation learning (Diffusion Policy, ACT) with reinforcement learning (SAC, PPO; 3 seeds
  each) on the Push-T manipulation task using LeRobot and Stable-Baselines3 with a shared
  50-episode evaluation (team of 3; I led the project and owned the RL workstream).
- Found that Diffusion Policy reached X% success with X demos while SAC needed X M environment steps
  for X%; behaviour cloning + RL fine-tuning reached X% with X% less compute.
- Applied UCB bandit allocation (from my published RL research) to choose among 4 reward-shaping
  variants, reaching X% success with X% of the training budget.
