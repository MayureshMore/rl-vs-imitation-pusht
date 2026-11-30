# P5 plan: imitation vs RL on Push-T

Lead: MM. Workstreams: RL (MM), Imitation (ZP), Evaluation & results (SP); paths in CLAUDE.md
section 12. Status: **approved by the lead (MM), 2026-11-29**; section 3 is tracked as GitHub issues #1-#20.

A first version of all three workstreams' code already exists (written by MM before the team split;
CONTRIBUTIONS.md). So ZP's and SP's first tasks are taking ownership of that code: read it, verify
it, close its gaps against the team rules, and run the experiments with it. Each owner then drives
their own sessions, and those commits are authored by them.

## 1. Milestones

Team start order: P5 starts after P2's M3, so weeks are relative to the P5 start.

| # | Milestone | Week | Owners | Depends on |
|---|---|---|---|---|
| M0 | Team setup merged (this PR) | 1 | MM | – |
| M1 | Interfaces agreed and pinned by tests | 1 | all three review | M0 |
| M2 | Baselines: pretrained Diffusion reproduced (images; keypoints if loadable), random floor, evaluator cross-checked against `lerobot-eval` | 1 | ZP, SP | M1 |
| M3 | Core comparison: SAC 3 seeds (MM) and Diffusion Policy on keypoints at 3-4 demo fractions (ZP), scored and plotted by the shared pipeline (SP) | 2 | all | M1, M2 |
| M4 | Lead-added extras: PPO 3 seeds, hybrids, UCB (MM); Diffusion and ACT on images, BC (ZP) | 2-3 | MM, ZP | M3 |
| M5 | Write-up: summary table, plots, GIFs, failure analysis, README headline | 3 | SP (pipeline), each owner (own section), MM (headline) | M3 (M4 optional) |

## 2. Interfaces between the workstreams

Frozen 2026-11-29 (MM-1, #2) and pinned by `tests/test_interfaces.py`, which CI runs. Changing
one now needs a PR reviewed by every workstream that uses it, with this section and the test
updated in the same PR.

### 2.1 Observation and action space (owner MM, used by ZP and SP)
`pushtbench/envs.py`
- `keypoint_obs_to_vec(env_state: (16,), agent_pos: (2,)) -> np.float32 (18,)`: `x / 256 - 1`, keypoints first.
- `action_to_unit(a_px) -> [-1, 1]` and `action_from_unit(u) -> pixels in [0, 512]` (clipped).
- `make_raw_env(obs: "keypoints" | "pixels")`: unmodified gym-pusht, 300-step limit. The evaluator only uses this.
- `make_rl_env(shaping="env")`: SB3 env, 18-dim obs, 2-dim action in [-1, 1]; Monitor records the env's own reward.

### 2.2 Demos (owner ZP, used by MM's hybrids)
`pushtbench/demos.py`
- `episodes_for_frac(frac: float) -> list[int]` from `configs/il/demo_subsets.json`:
  `{"dataset": str, "seed": int, "counts": {"0.10": 21, ...}, "subsets": {"0.10": [episode ids], ...}}`, nested.
- `load_bc_pairs(episodes) -> (obs (N,18), actions (N,2), n_episodes)`, every frame.
- `load_demo_transitions(episodes) -> DemoTransitions(obs, actions, next_obs, rewards, dones, episode_index, n_episodes)`;
  the last frame of each episode is dropped; `dones` = success only.

### 2.3 Policy adapter (owner SP, implemented for MM's and ZP's models)
`pushtbench/policies.py`: any object with
- `obs: "keypoints" | "pixels"`
- `reset() -> None` (start of each episode)
- `act(raw_obs: dict) -> np.float32 (2,)` in env pixels; all normalisation inside the adapter.

Implementations: `SB3Policy` (MM's models), `LeRobotPolicy`, `BCPolicy` (ZP's models), `RandomPolicy`.

### 2.4 Evaluation call (owner SP, called by everyone)
`pushtbench/evaluate.py`
- `run_episodes(policy, n_episodes=50, seed_start=1000, gif_prefix=None, ...) -> dict` with
  `success_rate, success_ci_low, success_ci_high, avg_sum_reward, avg_max_reward, avg_ep_len, per_episode, gifs`.
- `evaluate_and_log(policy, meta: dict, ...)`: runs the test protocol, appends one row to
  `results/evals.csv`, writes `results/eval_details/<run_id>__<step>.json`, where `<step>` is the
  larger of `env_steps` and `train_steps` (`final` if neither is given).
- `meta` keys = the columns below; unknown keys raise.

### 2.5 Result files (owner SP; columns are append-only)
- `results/evals.csv`: `timestamp, run_id, method, family, seed, obs, n_demos, demo_frac, env_steps,
  train_steps, train_hours, device, n_episodes, success_rate, success_ci_low, success_ci_high,
  avg_sum_reward, avg_max_reward, avg_ep_len, eval_seed_start, checkpoint, git_commit, notes`.
  To append (task SP-2): `config_path, dataset_repo, dataset_revision, wandb_run_id`.
- `results/il_runs.csv` (written by ZP's `train_il.sh`, one row per training session): `timestamp,
  run_id, policy, dataset, demo_frac, n_demos, steps, batch_size, seed, device, session_hours, output_dir`.
- `results/ucb_log.csv` (MM's `run_ucb.py`, one row per pull): `timestamp, mode, seed, pull, arm,
  arm_steps, total_steps, val_success_rate, val_avg_max_reward, score, ucb_scores, counts, train_hours_total`.

### 2.6 Names and locations
- `run_id`: `<method>[_f<demo_frac>]_s<seed>`, e.g. `sac_s0`, `diffusion_keypoints_f0.25_s0`
  (`default_run_id` in `train_rl.py`; `RUN_ID` in `train_il.sh`). UCB: `<mode>_s<seed>` for the
  selected arm's row and `<mode>_s<seed>_<arm>` for each arm's final test row.
- W&B project `rl-vs-imitation-pusht`; run name per team rule `<initials>-<experiment>-s<seed>`
  (not yet: task SP-3).
- Checkpoints (git-ignored): SB3 `outputs/<run_id>/checkpoints/step_<9 digits>.zip` and `final.zip`;
  LeRobot `outputs/il/<run_id>/checkpoints/<step>/pretrained_model/`.
- Overrides: `PUSHTBENCH_RESULTS`, `PUSHTBENCH_OUTPUTS`, `PUSHTBENCH_GIFS`, `PUSHTBENCH_PLOTS`.

## 3. Tasks (proposed GitHub issues)

Each task is a GitHub issue (number in brackets after the ID). Each is about 1-3 sessions. Labels: `owner:<XX>`, `ws:<rl|imitation|eval>`, `type:<type>`.

### Lead / all
| ID (issue) | Task | Owner | Acceptance criteria | Blocked by |
|---|---|---|---|---|
| MM-0 (#1) | Team setup PR (this branch) | MM | CI green; CODEOWNERS, template, docs present | – |
| MM-1 (#2) | Interfaces PR: freeze section 2, add tests that pin the CSV columns and the adapter protocol | MM | ZP and SP approve; schema tests in CI | MM-0 |

### RL (MM)
| ID (issue) | Task | Acceptance criteria | Blocked by |
|---|---|---|---|
| MM-2 (#3) | SAC, 3 seeds, 1M steps, on an idle machine | 3 runs in `evals.csv` every 50k steps; W&B links in README; timing in NOTES.md | MM-1 |
| MM-3 (#4) | Check the "hover under 95%" prediction; if seen, run `env_success` and log it as a failure/fix | NOTES.md entry with plot; decisions.md entry if the reward changes for any reported run | MM-2 |
| MM-4 (#5) | (extra) PPO, 3 seeds, 5M steps | 3 runs in `evals.csv` | MM-1 |
| MM-5 (#6) | (extra) Hybrids: BC→SAC and SAC demo buffer, 3 seeds each | rows in `evals.csv`; compared with SAC at equal env steps and train hours | MM-2, ZP-1 |
| MM-6 (#7) | (extra) UCB vs even split, 3 seeds | `ucb_log.csv` + `plots/ucb_vs_even.png` | MM-2 |
| MM-7 (#8) | README headline, resume bullets, final review | every number traces to `results/` | SP-5, ZP-4, MM-2 |

### Imitation (ZP)
| ID (issue) | Task | Acceptance criteria | Blocked by |
|---|---|---|---|
| ZP-1 (#9) | Take ownership: read and explain `demos.py`, `train_il.sh`, `lerobot_train.py`, `eval_il.py`; rerun `scripts/check_demos.py` | ZP can explain the subset sampler bug and its fix; `results/demo_check.json` committed by ZP | MM-0 |
| ZP-2 (#10) | Regression test for the LeRobot subset fix (tiny subset, sampler indices in range); decide whether to report the bug upstream | test in CI; decision noted | ZP-1 |
| ZP-3 (#11) | Colab/Kaggle timing; reproduce `lerobot/diffusion_pusht` (images) with `eval_pretrained.sh`; try `lerobot/diffusion_pusht_keypoints` | s/step in NOTES.md; reproduction row in `evals.csv`; decisions.md entry on the keypoint checkpoint (loads or not) | MM-1 |
| ZP-4 (#12) | Diffusion Policy on keypoints at 3-4 demo fractions (same steps for all) | the notebook's main cells switched to `diffusion_keypoints` (images become optional cells); one run per fraction trained, all checkpoints scored on GPU; `il_runs.csv` hours | ZP-3 |
| ZP-5 (#13) | (extra) Diffusion on images at the same fractions; ACT on 100% | rows in `evals.csv` | ZP-4 |
| ZP-6 (#14) | (extra) Plain BC at the same fractions | rows in `evals.csv`; BC vs Diffusion GIF pair | ZP-1 |

### Evaluation & results (SP)
| ID (issue) | Task | Acceptance criteria | Blocked by |
|---|---|---|---|
| SP-1 (#15) | Take ownership: read and explain `evaluate.py`, `policies.py`, `results.py`; sign off the protocol in decisions.md | SP can explain seeds, success flag, Wilson interval; README "Evaluation" section by SP | MM-0 |
| SP-2 (#16) | Append provenance columns (`config_path, dataset_repo, dataset_revision, wandb_run_id`) to `evals.csv`, filled by every caller | team rule section 5 met; tests | MM-1 |
| SP-3 (#17) | W&B run names `<initials>-<experiment>-s<seed>` in `tracking.py` and `train_il.sh` | names match in W&B | MM-1 |
| SP-4 (#18) | Random-policy floor; cross-check the evaluator against `lerobot-eval` on the same 50 seeds with the pretrained model | per-episode agreement written up in `docs/eval_protocol.md` | ZP-3 |
| SP-5 (#19) | Compute and cost accounting: GPU/CPU hours per method and a cost column from an hourly rate the team agrees on | summary table shows hours and cost; rate and its source in decisions.md | SP-2 |
| SP-6 (#20) | Results pipeline on real data: plots, `results/SUMMARY.md`, GIF table | regenerated from `results/` only; README tables pasted from it | MM-2, ZP-4 |

## 4. What can start now

- **Now (no dependencies):** MM-0 review, MM-1 drafting, ZP-1, SP-1, ZP-3 timing (Colab, any branch).
- **After MM-1:** MM-2 (SAC seeds), MM-4, SP-2, SP-3, ZP-3 reproduction.
- **Waits on another workstream:** ZP-4 on ZP-3; SP-4 on ZP-3; MM-5 on MM-2 and ZP-1; SP-6 on MM-2 and ZP-4; MM-7 on everything.
- **No hardware needed** anywhere in P5. GPU time (Colab/Kaggle) is the only shared resource: ZP's runs come first.
