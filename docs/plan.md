# P5 plan: imitation vs RL on Push-T

Lead: MM. Workstreams: RL (MM), Imitation (ZP), Evaluation & results (SP); paths in CLAUDE.md
section 12. Status: **v2, approved by the lead (MM), 2026-11-29**; tracked as issues #1-#20 and
#23-#28. v2 keeps v1's
workstreams, milestones and interfaces (section 2). It rebalances the tasks so each person has
about the same amount of work, orders them by week, and adds priorities, cut lines, decision
points and a compute plan.

## 0. Where we are

- All three workstreams have a first version of their code, smoke-tested end to end. MM wrote it
  before the split (CONTRIBUTIONS.md). There are no experiment results yet.
- Open: the setup PR #21 (closes #1) and the interfaces PR #22 (closes #2). ZP and SP are invited
  to the repo.
- The rest of the project is running the experiments, checking them, analysing them and writing
  them up. So each person's task list is: own your code, run your experiments, analyse them, write
  your section.

## 1. How the work is split

- Each person owns one workstream (CLAUDE.md section 1), runs its experiments under their own
  accounts, commits its results and writes its part of the README. Every task ends in commits by
  its owner.
- About the same effort each: roughly 12 sessions per person over W0-W3 (a planning estimate,
  not a measurement). That is about 4 sessions a week, with P5 as one of each person's two active
  workstreams (CLAUDE.md section 11).
- Priorities: **P0** = needed for the answer (the minimum scope); **P1** = lead extras that make
  the answer stronger; **P2** = nice to have. If we fall behind, P2 goes first (section 6).
- Reviews rotate, so everyone reviews every week: MM's PRs → ZP, ZP's → SP, SP's → MM. A PR that
  touches an interface also needs the owner of every workstream that uses it (section 2).
- Weeks count from the P5 start (team start order: after P2's M3). W0 is onboarding and can
  overlap with P2.

| # | Milestone | Week | Owners | Depends on |
|---|---|---|---|---|
| M0 | Team setup merged (#21) | W0 | MM; ZP and SP review | – |
| M1 | Interfaces agreed and pinned by tests (#22) | W0 | MM; ZP and SP approve | M0 |
| M2 | Baselines and plumbing: timing on both machines, pretrained Diffusion reproduced, random floor, evaluator cross-checked against `lerobot-eval`, provenance columns, results files that merge cleanly | W1 | all | M1 |
| M3 | Core comparison: SAC 3 seeds vs Diffusion Policy on keypoints at 3-4 demo fractions, scored and plotted by the shared pipeline | W2 | all | M2 |
| M4 | Extras (P1, then P2) | W2-W3 | MM, ZP; SP analyses | M3 |
| M5 | Write-up: summary table, plots, GIFs, failure analysis, README headline, everyone's own section | W3 | all | M3 |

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
  `results/evals/<run_id>.csv`, writes `results/eval_details/<run_id>__<step>.json`, where `<step>` is the
  larger of `env_steps` and `train_steps` (`final` if neither is given).
- `meta` keys = the columns below; unknown keys raise.

### 2.5 Result files (owner SP; columns are append-only)
- `results/evals/<run_id>.csv`: one file per run, one row per evaluation of that run, so branches
  that add different runs never edit the same file (SP-7, #26). Readers combine them with
  `pushtbench.results.load_evals()`. Columns: `timestamp, run_id, method, family, seed, obs, n_demos, demo_frac, env_steps,
  train_steps, train_hours, device, n_episodes, success_rate, success_ci_low, success_ci_high,
  avg_sum_reward, avg_max_reward, avg_ep_len, eval_seed_start, checkpoint, git_commit, notes`.
  Then the provenance columns (SP-2, #16): `config_path, dataset_repo, dataset_revision, wandb_run_id`
  (`dataset_revision` = the dataset's commit SHA on the Hub; "" where a column doesn't apply). A run's
  file written before a column was appended gets the new header on its next row, old rows padded.
  `config_path` is repo-relative. For imitation runs it points to LeRobot's `train_config.json`
  under `outputs/`, which is git-ignored: it identifies the run on the machine that trained it.
- `results/il_runs.csv` (written by SP's `train_il.sh`, one row per training session): `timestamp,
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

## 3. Tasks by person

IDs are stable from v1; the GitHub issue is in brackets. Sessions are a rough planning estimate.

### MM: lead, RL (about 12 sessions)

| ID (issue) | Task | P | Week | Acceptance criteria | Blocked by | Sessions |
|---|---|---|---|---|---|---|
| MM-0 (#1) | Setup PR #21 | P0 | W0 | CI green; ZP and SP reviewed the commits for their workstream; rebase-merged | – | 0.5 |
| MM-1 (#2) | Interfaces PR #22 | P0 | W0 | ZP and SP approve; merged | MM-0 | 0.5 |
| MM-2 (#3) | SAC: timing, then 3 seeds | P0 | W1-W2 | The 3 seeds start together on an idle machine; the time to their first 50k-step eval sets the step budget for all seeds (decision D1 in decisions.md; restart all seeds alike if it changes); 3 seeds in `evals.csv`; W&B link; CPU-hours and machine load in NOTES.md | MM-1 | 2 |
| MM-3 (#4) | Check the "hover under 95%" prediction | P0 | W2 | NOTES.md entry with a plot; if seen, `env_success` run and a failure/fix entry | MM-2 | 1 |
| MM-4 (#5) | PPO, 3 seeds | P1 | W2 | 3 runs in `evals.csv` | MM-2 (machine time) | 1 |
| MM-5 (#6) | Hybrids: BC→SAC and SAC with demos in every batch, 3 seeds each | P1 | W3 | rows in `evals.csv`; SP-8 compares them with SAC at equal env steps and equal train hours | MM-2, ZP-1 | 2 |
| MM-6 (#7) | UCB vs even split over 4 reward-shaping arms, 3 seeds | P1 | W3 | `ucb_log.csv`, `plots/ucb_vs_even.png` | MM-2 | 2 |
| MM-8 (#23) | RL write-up | P0 | W3 | README RL section; RL entries in "What failed and how I fixed it"; own resume bullets and interview answers (section 7) | MM-2 | 1 |
| MM-7 (#8) | README headline and final review | P0 | W3 | every number traces to `results/` and a commit; last task of the project | MM-8, ZP-8, SP-9 | 1 |

Lead work every week, not tracked as issues: `docs/STATUS.md` before the sync, decisions D1-D3,
assigning issues, merges.

### ZP: imitation (about 12 sessions)

| ID (issue) | Task | P | Week | Acceptance criteria | Blocked by | Sessions |
|---|---|---|---|---|---|---|
| ZP-1 (#9) | Own the imitation code | P0 | W0 | reviewed the imitation commit in #21 and section 2.2 in #22; can explain the LeRobot subset bug and its fix; reran `scripts/check_demos.py` and committed `results/demo_check.json` | MM-0 | 1 |
| ZP-2 (#10) | Regression test for the LeRobot subset fix; decide whether to report it upstream | P1 | W1 | test in CI; decision in decisions.md | ZP-1 | 1 |
| ZP-3 (#11) | GPU timing and pretrained reproduction | P0 | W1 | s/step and GPU in NOTES.md; reproduction row for `lerobot/diffusion_pusht` (images); whether `lerobot/diffusion_pusht_keypoints` loads, in decisions.md; IL step budget is decision D2 | MM-1, SP-7 | 2 |
| ZP-4 (#12) | Diffusion Policy on keypoints at demo fractions | P0 | W2 | notebook's main cells on `diffusion_keypoints`; 10%, 25% and 100% required, 50% if D2 allows; same steps for all; every checkpoint scored on the GPU; hours in `il_runs.csv`; checkpoint folder shared read-only with SP and MM | ZP-3 | 3 |
| ZP-6 (#14) | Plain BC at the same fractions (CPU) | P1 | W2 | rows in `evals.csv`; BC vs Diffusion GIF pair | ZP-1 | 1 |
| ZP-7 (#24) | Why does the policy beat its demos? | P1 | W3 | episode length and final coverage of Diffusion rollouts vs the demos, from `eval_details/` and `demo_check.json`; the finding (or its absence) in docs/demo_data.md | ZP-4 | 1 |
| ZP-5 (#13) | Diffusion Policy on images at the same fractions; ACT on 100% | P2 | W3 | rows in `evals.csv`; only if D3 says the GPU budget allows it | ZP-4, D3 | 2 |
| ZP-8 (#25) | Imitation write-up | P0 | W3 | README imitation section; IL entries in "What failed"; own resume bullets and interview answers (section 7) | ZP-4 | 1 |

### SP: evaluation and results (about 12 sessions)

| ID (issue) | Task | P | Week | Acceptance criteria | Blocked by | Sessions |
|---|---|---|---|---|---|---|
| SP-1 (#15) | Own the evaluation code | P0 | W0 | reviewed the two evaluation commits in #21 and sections 2.3-2.5 in #22 (incl. the `evaluate.py` fix); can explain seeds, the success flag and the Wilson interval; protocol signed off in decisions.md | MM-0 | 1 |
| SP-7 (#26) | Result files that merge cleanly | P0 | W1 | three branches appending to `results/evals.csv` conflict at the last line. Pick a fix (one file per run under `results/`, or a union merge) and update section 2.5 and its test in the same PR | SP-1 | 1 |
| SP-2 (#16) | Provenance columns `config_path, dataset_repo, dataset_revision, wandb_run_id`, filled by every caller | P0 | W1 | team rule section 5 met; tests | MM-1 | 1 |
| SP-3 (#17) | W&B run names `<initials>-<experiment>-s<seed>`; one W&B link per person in the README | P1 | W1 | names match; links work | MM-1 | 0.5 |
| SP-4 (#18) | Random-policy floor; cross-check the evaluator against `lerobot-eval` on the same 50 seeds | P0 | W1-W2 | random row in `evals.csv`; per-episode agreement written up in docs/eval_protocol.md | ZP-3 | 2 |
| SP-5 (#19) | Compute and cost accounting | P1 | W2 | GPU/CPU hours per method; a cost column from an hourly rate the team agrees on (rate and source in decisions.md) | SP-2 | 1.5 |
| SP-6 (#20) | Results pipeline on real data | P0 | W2-W3 | plots, `results/SUMMARY.md`, GIF table, regenerated from `results/` only | MM-2, ZP-4 | 2 |
| SP-8 (#27) | Statistics, and the mid-project check | P1 | W2-W3 | mean ± sd over seeds with intervals; comparisons at equal env steps and equal train hours (answers "does a hybrid beat both?"); end-of-W2 check (seeds flat at 0, hovering under 95%) that feeds D3 | SP-6 | 2 |
| SP-9 (#28) | Evaluation write-up | P0 | W3 | README Evaluation and Results sections; docs/failure_analysis.md assembled from MM's and ZP's entries; own resume bullets and interview answers (section 7) | SP-6 | 1 |

## 4. Week by week

| Week | MM | ZP | SP |
|---|---|---|---|
| W0 onboarding | Merge #21 and #22 after reviews; assign issues; STATUS | Accept invite; ZP-1; review #21, #22 | Accept invite; SP-1; review #21, #22 |
| W1 baselines and plumbing | MM-2 timing → D1; SAC seeds start (nights) | ZP-3 timing and reproduction → D2; ZP-2 | SP-7 and SP-2 first (before anyone commits results); SP-3; SP-4 random floor, cross-check once ZP-3 has a checkpoint |
| W2 core comparison | SAC seeds finish; MM-3; MM-4 PPO | ZP-4 Diffusion on keypoints; ZP-6 BC | SP-4 cross-check; SP-6 on the first results; SP-5; SP-8 mid-project check → D3 |
| W3 extras and write-up | MM-5, MM-6; MM-8; MM-7 last | ZP-7; ZP-5 if D3 allows; ZP-8 | SP-8 equal-compute comparison; SP-6 final; SP-9 |
| End of W3 | Cross-explain session: each person explains their workstream to the other two (30 min, CLAUDE.md section 10) | | |

What can start now, before #21 merges: reviews of #21 and #22, ZP-1, SP-1, and ZP-3's timing
cell (Colab, any branch).

## 5. Compute

- **CPU (RL, BC):** MM's Mac. RL seeds run when nobody else is working on it (nights), because
  train hours are wall-clock time; NOTES.md records the machine load next to every timing. ZP's BC
  runs are short and go in the daytime.
- **GPU (IL training, scoring, the `lerobot-eval` cross-check):** each person's own Colab or
  Kaggle account. ZP for training and scoring, SP for the cross-check. Quotas: check each
  provider's current limits; nothing in this plan assumes a number.
- **Checkpoints:** git-ignored. ZP keeps the LeRobot checkpoints in one Drive folder, shared
  read-only with SP (GIFs, cross-check) and MM (headline).
- **W&B:** each person's own entity, project `rl-vs-imitation-pusht`, until the team has a W&B
  team (decisions.md). The README lists one link per person (SP-3).

## 6. Decision points and cut lines

| # | When | Who | Decides |
|---|---|---|---|
| D1 | early W1 | MM | RL step budget per seed, from the time to the first 50k-step eval, so 3 seeds fit the nights in W1-W2 |
| D2 | end of W1 | ZP | IL steps per run and how many fractions fit the GPU quota (at least 10%, 25%, 100%) |
| D3 | end of W2 | MM, from SP-8's check | which P1 and P2 extras go ahead in W3 |

If we fall behind, cut in this order: ACT → Diffusion on images at fractions → the 50% fraction →
PPO → UCB → one of the two hybrids. P0 is never cut: SAC 3 seeds, Diffusion on keypoints at 3
fractions, the shared evaluation and its cross-check, the plots, and the headline.

## 7. Everyone's own write-up (W3)

Each person, for their own workstream:
- their README section and their entries in "What failed and how I fixed it" (symptom → cause →
  fix → before/after number);
- their resume bullets, drafted only from what CONTRIBUTIONS.md credits them with and numbers
  from `results/` (CLAUDE.md section 10);
- answers to the five questions in docs/interview_prep.md: their own workstream in depth, the
  other two at a high level.

## 8. Changes from v1

| Change | Issues |
|---|---|
| New tasks (#23-#28) | MM-8 RL write-up, ZP-7 demos vs policy, ZP-8 imitation write-up, SP-7 results that merge cleanly, SP-8 statistics and mid-project check, SP-9 evaluation write-up |
| Reworded | MM-2 (timing and D1 first), ZP-1 and SP-1 (review duties), ZP-3 (D2), ZP-4 (10/25/100% required, 50% optional), SP-4 (random floor first), SP-6 (statistics moved to SP-8), MM-7 (waits on all three write-ups) |
| Priorities and weeks | every issue has a `P0`/`P1`/`P2` label and its week in the body; `blocked` marks issues waiting on another person's task |
| Unchanged | workstreams, interfaces (section 2), milestones M0-M5, issue numbers #1-#20 |
