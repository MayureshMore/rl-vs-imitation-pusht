# Decisions

Dated entries for every design or evaluation decision. Changing an earlier decision needs a new
entry that says why. Owner: the lead (MM).

## 2026-11-29: scope is the minimum version plus lead-added extras
- Core comparison (team scope): Diffusion Policy at several demo fractions vs SAC with 3 seeds, on
  the **same keypoint observations** (T corners + agent position, `lerobot/pusht_keypoints`), one
  shared 50-episode evaluation.
- Added by the lead: Diffusion Policy and ACT on images (`lerobot/pusht`), PPO with 3 seeds, the
  BC→RL and demo-buffer hybrids, plain BC, and the UCB reward-shaping bandit.
- The headline comparison is the same-observation one (`diffusion_keypoints` vs `sac`); image
  results are reported separately.

## 2026-11-29: evaluation protocol (frozen before any experiment)
- 50 episodes on unmodified `gym_pusht/PushT-v0`, 300-step limit; episode k reset with seed
  1000 + k (seeds 1000-1049, same as `lerobot-eval --seed=1000`); torch/numpy reseeded per episode.
- Success = the env's `is_success` flag (coverage > 95%) at any step. Also logged: average sum of
  env rewards, average max reward, average episode length, 95% Wilson interval.
- Choices (bandit arm scores, any early stopping) use validation seeds 5000 + k, never test seeds.
- Reported number per run = its final checkpoint; best checkpoint shown for reference only.
- Train hours = wall-clock training time, evaluation excluded, with the hardware named. RL timing
  runs only on an otherwise idle machine.
- Details: `docs/eval_protocol.md`. Implementation: `pushtbench/evaluate.py`.

## 2026-11-29: demo fractions
- Nested subsets of the 206 demos, fixed by seed 0: 10% = 21, 25% = 52, 50% = 103, 100% = 206
  episodes (`configs/il/demo_subsets.json`). The team scope asks for 2-3; four were kept because
  the lead added them, and 50% can be dropped if GPU time runs short.
- Same number of gradient steps for every fraction.

## 2026-11-29: pretrained baselines to reproduce first
- Images: `lerobot/diffusion_pusht`, model card 65.4% success over 500 episodes. Needs migration
  to LeRobot 0.4 processors (`scripts/eval_pretrained.sh`).
- Keypoints: `lerobot/diffusion_pusht_keypoints`, its `eval_info.json` reports 71.0% over 500
  episodes. Its config uses an older LeRobot format; whether 0.4.4 can load it is TODO(measure).
- With 50 episodes the 95% interval is about ±13 points, so "reproduced" means landing inside it.

## 2026-11-29: UCB settings
- UCB1 (no context) with c = 0.5 and "latest score" as the arm value; arm score = max coverage on
  20 validation episodes. With 20 pulls and 0.1 gaps, simulated c = 1 gives the best arm ~6/20
  pulls (even split 5) and c = 0.2 can starve it (`tests/test_ucb.py`).

## 2026-11-29: no attribution trailers
- No `Co-Authored-By`, `Authored-by` or similar lines in commits, PRs or files in this repo. Pair
  contributions are recorded in `CONTRIBUTIONS.md`. Commit author = the human driving the session.

## 2026-11-29: where P5 lives
- GitHub: `MayureshMore/rl-vs-imitation-pusht`, private until there are real results; ZP and SP
  are collaborators. Move it if the team creates a GitHub organization.
- GitHub only allows branch protection on a private repo with GitHub Pro, so `main` is not
  protected by GitHub yet. Until the repo goes public (then protect it: CI `lint` + `test`
  required, 1 approval, no force-push), the CLAUDE.md section 3 rules hold by convention:
  no direct pushes, 1 approval from someone other than the author, CI green, rebase-merge only
  (squash and merge commits are switched off in the repo settings).
- Hugging Face: nothing uploaded by P5; `<hf-org>` stays an open team decision.
- W&B: project `rl-vs-imitation-pusht` in each person's own entity (`WANDB_ENTITY` empty) until
  `<wandb-team>` exists.

## 2026-11-30: repo public, `main` protected by GitHub
- The repo is public, because on the free plan GitHub only protects branches of public repos.
  This replaces "private until there are real results" in the entry above.
- `main`: changes only through PRs; 1 approving review, and a new push dismisses old approvals;
  CI `lint` and `test` must pass on a branch that is up to date with `main`; no force-push or
  deletion. Admins are included, so the lead's PRs need an approval too.
- Before the switch, gitleaks scanned all 17 commits on every branch: no secrets. Issues, PRs and
  the team's GitHub handles are now visible to anyone.

## 2026-11-29: plan v2
- docs/plan.md v2 replaces v1: same workstreams, interfaces and milestones; tasks rebalanced to about
  12 sessions per person, ordered by week (W0-W3), with priorities P0/P1/P2, decision points
  D1-D3 and a cut order (ACT → images at fractions → the 50% fraction → PPO → UCB → one hybrid).
  P0 is never cut. Six new issues (#23-#28); #1-#20 rewritten to match.
- Reviews rotate: MM's PRs → ZP, ZP's → SP, SP's → MM.

## 2026-11-29: interfaces frozen
- docs/plan.md section 2 is frozen and pinned by `tests/test_interfaces.py` (MM-1, #2). A change
  to one of them updates that section and the test in the same PR, reviewed by every workstream
  that uses it.
- Per-episode files are named `<run_id>__<step>` with `<step>` = the larger of env and gradient
  steps. Before this, an RL run's step-0 evaluation was saved as `<run_id>__final.json`.

## 2026-11-29: plan approved
- `docs/plan.md` approved by the lead: milestones M0-M5, the workstream interfaces in its section 2
  and the task list in its section 3. Interfaces are frozen by the MM-1 PR; changing one after that
  needs a PR reviewed by every workstream that uses it.

## 2026-11-30: LeRobot subset sampler fix stays local, not reported upstream (ZP-2, #10)
- The bug (`EpisodeAwareSampler` yields full-dataset frame indices when `--dataset.episodes`
  loads a subset) is already fixed upstream: from LeRobot v0.6.0 (huggingface/lerobot#3824) the
  sampler takes an `absolute_to_relative_idx` map and `lerobot_train.py` passes the dataset's
  map. v0.4.4, v0.5.0 and v0.5.1 still have the bug. So there is nothing new to report.
- We stay on the pinned 0.4.4 with `pushtbench.lerobot_train`'s patch; upgrading mid-project
  would change the training code under the runs being compared.
- `tests/test_lerobot_train.py` pins the fix and also checks that the unpatched 0.4.4 sampler
  still goes out of range. If that check starts failing after an upgrade, drop the patch.

## 2026-12-01: one results file per run (SP-7, #26)
- **Decision (SP, interface change reviewed by MM and ZP):** evaluation rows go to
  `results/evals/<run_id>.csv`, one file per run, instead of the shared `results/evals.csv`.
  Readers combine them with `pushtbench.results.load_evals()`. Columns are unchanged and stay
  append-only.
- **Why:** every branch that added results appended to the last line of the shared file, so any
  two such branches conflicted on merge and on rebase (shown on throwaway branches). With one file
  per run, branches that add different runs never touch the same file.
- **Not chosen:** `merge=union` for the CSV in `.gitattributes`. It would depend on how GitHub's
  "Rebase and merge" treats merge drivers, which we'd have to verify and which could break without
  anyone noticing.
- **Consequences:** a row needs a `run_id` (an empty one raises). An old `results/evals.csv` is not
  read; `load_evals()` warns if one is present, so its rows are split into per-run files rather
  than silently dropped. `il_runs.csv` and `ucb_log.csv` keep one file each, since each has a
  single writer.

## 2026-11-30: D1, SAC step budget stays at 1M env steps per seed
- Measured (MM-2, #3): 3 seeds in parallel on the M3 Max, 2 torch threads each, take 2.41-2.47
  train hours to 1M. Three seeds fit in one afternoon, well inside the plan's nights in W1-W2.
  Timing and machine load are in NOTES.md (2026-11-30).
- The rule set before the runs: if success is still rising at 1M, raise the budget and rerun all
  three seeds alike. It is not: success is 0/50 for every seed at 1M and never above 1/50. So the
  budget stays at 1M, and `configs/rl/sac.yaml` is unchanged.
- Average max reward is still rising for two seeds, but the curves show SAC holding the T at about
  80% coverage instead of finishing (MM-3, `plots/sac_hover.png`). More steps don't address that.
  The `env_success` variant does, so it runs next at the same 1M budget.
- Revisit if `env_success` also stays near 0% while its reward is still rising at 1M. That would
  be a new entry, with all seeds rerun alike.

## 2026-11-30: D1 revisited, SAC stays at 1M env steps per seed
- Trigger: the revisit rule in the D1 entry above. `env_success` (`sac_env_success_s0..s2`, 3 seeds
  x 1M) stays near 0% (0/50, 0/50, 3/50 at 1M) while average max reward is still rising for seeds
  1 and 2 (0.80 to 0.86 and 0.80 to 0.88 over the last 300k steps).
- Decision: keep 1M env steps per seed for SAC and its shaping variants. `configs/rl/sac.yaml` is
  unchanged and nothing is rerun.
- Why: success is not rising. The D1 entry expected `env_success` to fix the hover; it didn't. The
  comparison (`scripts/compare_shaping.py`, `docs/failure_analysis.md`) shows the bottleneck is
  reaching the bar during training, and more steps help that only slowly (average max reward
  +0.06-0.08 per 300k steps). Demos in every SAC batch (MM-5, #6) and the reach/goal shaping arms
  (MM-6, #7) target it directly. Machine time goes to those and PPO (MM-4, #5): rerunning three
  seeds at 2M would take about 5 hours (from 2.4 train hours per 1M).
- Consequence: SAC is reported at 1M env steps. The RL write-up (MM-8, #23) says SAC was not
  tested past 1M and that its reward was still rising slowly there.

## 2026-12-03: PPO budget, 5M env steps per seed with `ent_coef: 0.0`
- D1 covers SAC only, so PPO's budget had no entry. This one records it after the runs (MM-4, #5),
  from what the repo has.
- Setting: `configs/rl/ppo.yaml` has `total_timesteps: 5_000_000` (8 envs, eval every 250k) and
  `ent_coef: 0.0`, both since the first version of the repo (`268c657`, 2026-11-29). `ppo_s0..s2`
  and `ppo_reach_goal_s0..s2` ran with it unchanged.
- Why 5M: the only recorded reason is the config's comment: PPO is on-policy, so it gets a bigger
  env-step budget than SAC, and the plots compare both on the same env-steps axis. Not recorded:
  why 5M rather than another multiple of SAC's 1M. No timing run set it, the way MM-2 set D1.
- Cost, measured afterwards (NOTES.md, 2026-12-01, PPO): 0.54-0.56 train hours per seed (0.62
  with `reach_goal`), against SAC's 2.41-2.47 for 1M (D1).
- `ent_coef: 0.0` is SB3's default for PPO: no entropy bonus. No other reason for it is recorded.
  It matters for the result: the action spread falls from 0.60 to 0.04 / 0.10 / 0.05 (0.02 with
  `reach_goal`) with 0/50 at every checkpoint. `docs/failure_analysis.md` calls the collapse a
  hypothesis, and an entropy bonus is the first fix it lists.
- Decision: PPO is reported at 5M env steps with `ent_coef: 0.0`. No more PPO runs unless D3 keeps
  PPO (fourth in the cut order). An entropy-bonus run or a bigger budget would be a new entry, with
  all seeds run alike.
