# Contributions

Who did what in P5, kept current in every PR. Resume bullets and paper credit follow this file only.
Team of 3 until the 2026-12-07 restructure, MM and SP since; workstreams in CLAUDE.md section 12.

## Mayuresh More (MM): lead, RL workstream

Owns: Push-T wrapper for Stable-Baselines3, SAC with 3 seeds, and the extras added as lead (PPO,
BC/demo-buffer hybrids, UCB reward-shaping bandit). Owns scope, `docs/decisions.md` and merges.

- 2026-11-29: initial version of the whole repo, before the team split was set, across all three
  workstreams:
  - RL: keypoint env wrappers, reward-shaping variants, SAC/PPO training with periodic evaluation,
    BC initialisation of SB3 actors, demo-mixing replay buffer, UCB1 allocator and runner.
  - Imitation (owned by ZP until 2026-12-07, now by SP): demo loader and nested demo subsets, BC
    baseline, `train_il.sh`, the LeRobot demo-subset sampler fix, checkpoint scoring, pretrained
    reproduction script, Colab notebook, demo/simulator checks.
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
- 2026-12-01, prep for MM-5 (#6): the demo buffer can run with the success bonus
  (`--demo-buffer --shaping env_success`); found that the demo buffer holds no successful
  transitions.
- 2026-12-07: restructure (#56): imitation moves to SP, no new RL runs; `CLAUDE.md` section 12,
  `.github/CODEOWNERS` and the decision entry.

## Zeel Patel (ZP): imitation workstream until 2026-12-07

Owned the imitation workstream until the 2026-12-07 restructure; not on P5 since. Her plain BC
baseline (ZP-6, #33) and the Colab training fixes (ZP-3, #31) are credited here by the entries
those two PRs add when they merge.

- 2026-11-30: Regression test for the LeRobot demo-subset sampler fix, and the upstream
  decision (ZP-2, #10).
- 2026-11-30: Reran the demo/simulator check and committed `results/demo_check.json` (ZP-1, #9).

## Shradha Pujari (SP): imitation, evaluation and results workstreams

Owns: the shared evaluation script, compute and cost accounting, results pipeline and plots, and
since the 2026-12-07 restructure Diffusion Policy at the demo fractions, the demos-vs-rollouts
analysis and statistics. Takes over the imitation, evaluation and results code listed above under
MM.

- 2026-11-30: Results JSON files end with a newline, so committed results pass lint; `rel()`
  writes repo-relative paths with forward slashes on every OS.
- 2026-11-30: Results files that merge cleanly: one `results/evals/<run_id>.csv` per run, read back
  with `load_evals()`; interface section 2.5 and its test updated (SP-7, #26).
- 2026-12-01: `eval_pretrained.sh` loads `lerobot/diffusion_pusht` directly (the Hub checkpoint
  was converted upstream, and re-migrating it dropped its normalization stats); `LeRobotPolicy`
  now refuses a checkpoint without stats (SP-10, #11).
