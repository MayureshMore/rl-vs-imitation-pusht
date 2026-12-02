# Handoff

Updated at the end of every session: done, next, blockers, who drove. Newest at the top.

## 2026-12-01 (driver: SP): reviews under plan v3, SP-10 prep, #52

**Done**
- Reviews posted: #29 re-approved (only rebased since my earlier approval), #43, #44 and #47
  approved after running their tests merged with `main` and checking their claims (demo data, SB3
  2.9.2 seeding, SAC's entropy-weight use). Commented on #31 (the heartbeat's `sleep 60` keeps the
  script's output pipe open, so piped runs and the bash tests hang up to 61 s; one-line fix) and on
  #42, #45, #46, #48 and #49 (their result rows aren't committed yet, so the numbers can't be
  checked; #49 types numbers into the README). #51 left for a decision.
- #52: `scripts/eval_pretrained.sh` re-migrated `lerobot/diffusion_pusht`, which LeRobot already
  converted on the Hub on 2026-11-30 (`046fc28`). The migration dropped the normalization stats and
  the policy output (1, 1) px, so the reproduction would have scored about 0%. Now the script scores
  the Hub model directly, and `LeRobotPolicy` refuses a checkpoint without stats.
- SP-10 question answered: `lerobot/diffusion_pusht_keypoints` loads in LeRobot 0.4.4 as-is (its
  Hub repo has processor files); migrating it fails (no `train_config.json`) and isn't needed.

**Next**
- SP (GPU): timing on Colab, 300 steps each of `diffusion` and `diffusion_keypoints`; s/step and
  the GPU go in NOTES.md.
- SP (GPU), after #52 and ideally #35/#36 merge: `scripts/eval_pretrained.sh cuda` (reproduced if
  about 52-78%). Then D2 with MM, and the keypoint-checkpoint finding in decisions.md.
- MM: review #52. Zeel: the one-line fix on #31.

**Blockers**
- The reproduction waits on #52 (otherwise it scores the stats-less copy); its row lands in the
  final format only after #35 and #36.

**Notes for the next driver**
- `lerobot/pusht` (images): the Hub's `main` differs from tag `v3.0`, which LeRobot trains on.
- A local `outputs/pretrained/diffusion_pusht` migrated after 2026-11-30 has no stats; delete it.

## 2026-12-01 (driver: SP): plan v3 sign-off, SP-3/SP-4/SP-5 PRs, review fixes

**Done**
- Plan v3 (#41) approved: SP owns the Diffusion Policy experiment (SP-10 #11, SP-11 #12, SP-12
  #24, imitation write-up in SP-9 #28) plus evaluation, results, cost and plots.
- #34 merged (results JSON newline, forward slashes in `rel()`).
- New PRs: #37 (SP-3, W&B run names `<initials>-<experiment>-s<seed>` in `tracking.py` and
  `train_il.sh`), #38 (`lerobot-eval` cross-check script; start states match LeRobot's `make_env`
  exactly), #39 (SP-5, train hours and cost per method in SUMMARY.md, stacked on #36), #40 (device
  column records the CPU model, not `cpu:arm`).
- Review fixes pushed and answered on all six:
  - #35: rows without a `run_id` are refused; an old single `results/evals.csv` is warned about.
  - #36: `config_path` repo-relative in every caller; plan.md 2.5 notes that IL configs live in
    git-ignored `outputs/`.
  - #37: notebook initials `sp`; the bash test is skipped on Windows.
  - #38: reads `eval_info.json`'s real `per_task` layout.
  - #39: cost priced per run; rates in `configs/cost_rates.yaml` (GCP on-demand, Iowa, read
    2026-12-01: CPU $0.067/h, T4 $0.54/h; MPS unpriced), recorded in decisions.md.
  - #40: Windows reads the CPU name from the registry.

**Next**
- MM/ZP: merge #29, then #35 → #36 → #39 (first approval merges). #37, #38, #40 target `main`.
- SP: after #29 and #35 merge, rebase the stack (decisions.md and handoff.md will conflict: keep
  all entries), update the plan.md task table's `evals.csv` mentions, and commit the SP-1 sign-off
  on `sp/docs/eval-signoff`. #39 only links #19 once it targets `main`.
- SP: SP-10 on Colab (GPU timing, pretrained Diffusion repro); the SP-4 random floor once #35/#36
  are in `main`, the cross-check after SP-10.
- SP: create a W&B login and fill in the README run links.

**Blockers**
- #29 needs re-approving: SP's approval was dismissed again (2026-12-02 02:25 UTC).
- The SP-1 sign-off and the stack rebase wait on #29 and #35.

## 2026-11-30 (driver: ZP): ZP-2 regression test for the subset sampler fix

**Done**
- `tests/test_lerobot_train.py`: a fake subset dataset with LeRobot's `_absolute_to_relative_idx`
  map, so CI needs no download. Checks every index is in range for several subsets, the frames are
  the same ones relabelled (last frames still dropped), the unpatched 0.4.4 sampler goes out of
  range, nothing changes with all episodes, and `patch()` swaps the sampler in.
- Upstream decision in docs/decisions.md: LeRobot fixed this in v0.6.0, so nothing to report; we
  keep the patch on 0.4.4.

**Next**
- ZP-1 (#9): rerun `scripts/check_demos.py` and commit `results/demo_check.json`.
- ZP-3 (#11): GPU timing and the pretrained reproduction on Colab.

## 2026-11-30 (driver: MM): repo public, `main` protected

**Done**
- Repo made public; `main` now protected by GitHub (PRs only, 1 approval, CI `lint` + `test`,
  no force-push or deletion, admins included). gitleaks found no secrets in the full history.

**Next**
- Unchanged: ZP and SP review #21, #22 and #29; MM merges them in that order. GitHub now
  blocks #21 until it has an approval.

## 2026-11-30 (driver: SP): onboarding, reviews, SP-7 and SP-2

**Done**
- Setup on SP's Mac with a uv venv (Python 3.10, same pins as `environment.yml`; no conda there):
  `pytest -q` 53 passed, pre-commit installed.
- Reviews: #22 approved (non-blocking: the CLI's `--env-steps 1e6` crashes `detail_tag` after the
  row is written). ZP's PRs: #30 and #32 approved; #31 changes requested (the resume fallback can
  pick a half-written checkpoint; LeRobot writes `training_state/` last); #33 commented (rows are
  from a dirty tree, `8b38f55-dirty`; rerun after SP-7/SP-2).
- #34: `write_json` ends files with a newline (the lint failure on #32/#33) and `rel()` writes
  forward slashes on every OS.
- #35 (SP-7, #26): one `results/evals/<run_id>.csv` per run, read with `load_evals()`. Shown on
  throwaway branches: the old shared `evals.csv` conflicts on merge and rebase, the new layout
  doesn't.
- #36 (SP-2, #16, stacked on #35): provenance columns `config_path, dataset_repo,
  dataset_revision, wandb_run_id`, filled by all five callers; old files get the new header.

**Next**
- MM: review #34, #35, #36. ZP: re-approve #29 (its approval was dismissed by the retarget).
- SP: after #29 merges, the SP-1 protocol sign-off in decisions.md (`sp/docs/eval-signoff`).
  Then SP-3 (W&B run names) and the SP-4 random floor, once #35/#36 are in `main`.
- ZP: rebase #30 onto `main`; fix #31; rerun #33's BC rows from a clean tree after #35/#36.
- MM: rebase `mm/exp/sac-seeds` onto #35/#36 before opening its PR, so its rows use the new
  layout and columns.

**Blockers**
- SP-1 sign-off waits on #29 (both edit `docs/decisions.md`).
- SP-4 cross-check waits on ZP-3 (#11).

**Notes for the next driver**
- For `lerobot/pusht` (images), the Hub's `main` differs from tag `v3.0`, which LeRobot trains on;
  `lerobot/pusht_keypoints` has both at `ace8c161a6`. Relevant to ZP-5.
- SP follow-ups from reading the evaluator: validate `meta` keys before the 50 episodes run;
  `LeRobotPolicy.act` doesn't clip to [0, 512] (check during SP-4); CUDA isn't fully
  deterministic, so Diffusion reruns on a GPU may differ slightly.

## 2026-11-29, third session (driver: MM): plan v2

**Done**
- docs/plan.md v2 approved: about 12 sessions per person over W0-W3, priorities P0-P2, decision
  points D1-D3, cut order, compute plan, review rotation. PLAN.md commands tagged by owner.
- GitHub: labels P0/P1/P2; new issues #23-#28; #1-#20 rewritten to match v2.

**Next**
- ZP and SP: accept the invite; MM assigns #9-#20 and #24-#28 to them.
- W0 tasks in docs/plan.md section 4.

**Blockers**
- Reviews of #21, #22 and this PR wait on the invites.

## 2026-11-29, second session (driver: MM): MM-1 interfaces (#2)

**Done**
- `tests/test_interfaces.py` pins docs/plan.md section 2 (obs/action space, demos, policy
  adapters, evaluation call, CSV columns, run IDs, checkpoint names); section 2 marked frozen.
- Fixed: an RL run's step-0 evaluation was saved as `<run_id>__final.json`.
- CI on the setup PR (#21) fixed by pinning CPU torch 2.10.0; Auto-fix is on for #21.

**Next**
- ZP and SP: accept the repo invite, review #21 (their commits) and the interfaces PR (2.2 for
  ZP, 2.3-2.5 for SP).
- MM: after both merge, MM-2 (#3) SAC seeds on an idle machine.

**Blockers**
- Reviews need ZP and SP to accept the invite first.

## 2026-11-29 (driver: MM)

**Done**
- Built the first version of the whole repo (see CONTRIBUTIONS.md) and smoke-tested every entry
  point into a scratch folder: SAC, PPO, BC→SAC, BC→PPO, SAC demo buffer, BC, UCB, even split,
  LeRobot training of Diffusion (keypoints and images) and ACT on 21 demos with resume, scoring
  LeRobot checkpoints, plots, summary table, GIFs. `pytest -q`: 25 passed.
- Team setup files: CLAUDE.md, CODEOWNERS, PR template, CONTRIBUTIONS.md, STATUS, decisions,
  pre-commit, CI workflow. `docs/plan.md` with workstream issues, approved by MM.
- GitHub: private repo `MayureshMore/rl-vs-imitation-pusht`, labels, milestones M0-M5, issues
  #1-#20 from docs/plan.md section 3 (MM's assigned); ZP and SP invited with write access.

**Next**
- ZP and SP: accept the repo invite; MM then assigns them their issues (#9-#20).
- Setup PR (closes #1): ZP reviews the imitation commit, SP the evaluation commit; rebase-merge after CI.
- Then each owner drives their own first issue (docs/plan.md section 4).

**Blockers**
- None for P5. Team-wide: Hugging Face org and W&B team are still open (CLAUDE.md section 1).

**Notes for the next driver**
- Scoring Diffusion Policy on the Mac's GPU is very slow (2 episodes took ~30 min with the machine
  loaded); score on the Colab GPU.
- Activate the env first: `conda activate pusht`.
