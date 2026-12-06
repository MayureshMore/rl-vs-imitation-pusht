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
  - Imitation (owned by ZP until plan v3, now by SP; BC by ZP): demo loader and nested demo
    subsets, BC baseline, `train_il.sh`, the LeRobot demo-subset sampler fix, checkpoint scoring,
    pretrained reproduction script, Colab notebook, demo/simulator checks.
  - Evaluation & results (now owned by SP; the GIF script by ZP): shared 50-episode evaluator,
    policy adapters, results CSV and Wilson intervals, W&B helpers, plots and summary table, GIF
    script, seed runner.
  - Tests for all of the above; team setup files and `docs/plan.md`.
  - Setup findings: demo replay and reward checks, `reset_to_state` offset, LeRobot subset bug,
    OpenCV/SDL conflict (NOTES.md, 2026-11-29).
- 2026-11-29: plan v2 (docs/plan.md): tasks for all three by week, priorities, cut lines, issues
  #23-#28.
- 2026-12-01: plan v3 (docs/plan.md): the Diffusion Policy experiment moves to SP; ZP owns the
  baselines and extras.
- 2026-11-29, MM-1 (#2): interface tests for all three workstreams (`tests/test_interfaces.py`),
  the RL run-ID helper, and a fix in the evaluation workstream's per-episode file names (step-0
  RL evaluations were saved as `final`).
- 2026-12-01, prep for MM-5 (#6): the demo buffer can run with the success bonus
  (`--demo-buffer --shaping env_success`); found that the demo buffer holds no successful
  transitions.

## Zeel Patel (ZP): baselines and extras workstream

Owns (plan v3, 2026-12-01): plain BC at the demo fractions, Diffusion Policy on images and ACT,
and the GIFs (`pushtbench/bc.py`, `scripts/make_gifs.py`). Owned the imitation workstream until
plan v3; work done in that time stays credited here.

- 2026-11-30: Regression test for the LeRobot demo-subset sampler fix, and the upstream
  decision (ZP-2, #10).
- 2026-11-30: Reran the demo/simulator check and committed `results/demo_check.json` (ZP-1, #9).

## Shradha Pujari (SP): imitation and evaluation workstream

Owns (plan v3, 2026-12-01): Diffusion Policy at the demo fractions, the shared evaluation script,
compute and cost accounting, results pipeline and plots. Takes over the imitation and evaluation
code listed above under MM, except BC and the GIF script.

- 2026-11-30: Results JSON files end with a newline, so committed results pass lint; `rel()`
  writes repo-relative paths with forward slashes on every OS.
- 2026-11-30: Results files that merge cleanly: one `results/evals/<run_id>.csv` per run, read back
  with `load_evals()`; interface section 2.5 and its test updated (SP-7, #26).
- 2026-12-01: `eval_pretrained.sh` loads `lerobot/diffusion_pusht` directly (the Hub checkpoint
  was converted upstream, and re-migrating it dropped its normalization stats); `LeRobotPolicy`
  now refuses a checkpoint without stats (SP-10, #11).
