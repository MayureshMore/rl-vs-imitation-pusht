# Contributions

Who did what in P5, kept current in every PR. Resume bullets and paper credit follow this file only.
Team of 3; each person owns one workstream (CLAUDE.md section 12).

## Mayuresh More (MM): lead, RL workstream

Owns: Push-T wrapper for Stable-Baselines3, SAC with 3 seeds, and the extras added as lead (PPO,
BC/demo-buffer hybrids, UCB reward-shaping bandit). Owns scope, `docs/decisions.md` and merges.

- 2026-11-29: initial version of the whole repo, before the team split was set, across all three
  workstreams:
  - RL: keypoint env wrappers, reward-shaping variants, SAC/PPO training with periodic evaluation,
    BC initialisation of SB3 actors, demo-mixing replay buffer, UCB1 allocator and runner.
  - Imitation (now owned by ZP): demo loader and nested demo subsets, BC baseline, `train_il.sh`,
    the LeRobot demo-subset sampler fix, checkpoint scoring, pretrained reproduction script, Colab
    notebook, demo/simulator checks.
  - Evaluation & results (now owned by SP): shared 50-episode evaluator, policy adapters, results
    CSV and Wilson intervals, W&B helpers, plots and summary table, GIF script, seed runner.
  - Tests for all of the above; team setup files and `docs/plan.md`.
  - Setup findings: demo replay and reward checks, `reset_to_state` offset, LeRobot subset bug,
    OpenCV/SDL conflict (NOTES.md, 2026-11-29).
- 2026-11-29: plan v2 (docs/plan.md): tasks for all three by week, priorities, cut lines, issues
  #23-#28.
- 2026-11-29, MM-1 (#2): interface tests for all three workstreams (`tests/test_interfaces.py`),
  the RL run-ID helper, and a fix in the evaluation workstream's per-episode file names (step-0
  RL evaluations were saved as `final`).
- 2026-11-30, MM-2 (#3) and MM-3 (#4): ran SAC with 3 seeds to 1M steps, measured the timing and
  set D1. Found that SAC hovers under the success bar, using `scripts/plot_hover.py` (a plot in
  the evaluation workstream's `plots/`).
- 2026-11-30, MM-3 (#4): tested the success-bonus fix (`env_success`, 3 seeds x 1M) and showed why
  it barely helps: SAC rarely succeeds in training, so the bonus rarely applies
  (`scripts/compare_shaping.py`, `docs/failure_analysis.md`).
- 2026-12-01, MM-4 (#5): ran PPO with 3 seeds to 5M steps and with `reach_goal` shaping; found
  that PPO's exploration collapses before it finds the reward (`scripts/plot_exploration.py`,
  `docs/failure_analysis.md`).
- 2026-12-01, prep for MM-5 (#6): the demo buffer can run with the success bonus
  (`--demo-buffer --shaping env_success`); found that the demo buffer holds no successful
  transitions.
- 2026-12-01, MM-6 (#7): ran UCB vs an even split over 4 reward-shaping arms, 3 seeds each;
  UCB found a shaping arm and matched the even split's final score at 65% of the budget.
- 2026-12-01, MM-5 (#6): ran the two hybrids, 3 seeds each; found that demos in every batch
  speed SAC up and that BC→SAC loses the BC policy (entropy blowup during the warmup, then
  drift), and checked three fixes (`docs/failure_analysis.md`).
- 2026-12-01, MM-8 (#23): RL write-up: the README's RL failure entries and UCB result, and the RL
  answers in `docs/interview_prep.md` (numbers from `results/` still to fill).

## Zeel Patel (ZP): imitation workstream

Owns: Diffusion Policy at 2-4 demo fractions (and ACT, BC). Takes over the imitation code listed
above under MM.

- 2026-11-30: Regression test for the LeRobot demo-subset sampler fix, and the upstream
  decision (ZP-2, #10).
- 2026-11-30: Reran the demo/simulator check and committed `results/demo_check.json` (ZP-1, #9).

## Shradha Pujari (SP): evaluation and results workstream

Owns: the shared evaluation script, compute and cost accounting, results pipeline and plots. Takes
over the evaluation and results code listed above under MM.

- 2026-11-30: Results JSON files end with a newline, so committed results pass lint; `rel()`
  writes repo-relative paths with forward slashes on every OS.
- 2026-11-30: Results files that merge cleanly: one `results/evals/<run_id>.csv` per run, read back
  with `load_evals()`; interface section 2.5 and its test updated (SP-7, #26).
- 2026-12-01: `eval_pretrained.sh` loads `lerobot/diffusion_pusht` directly (the Hub checkpoint
  was converted upstream, and re-migrating it dropped its normalization stats); `LeRobotPolicy`
  now refuses a checkpoint without stats (SP-10, #11).
