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

## 2026-12-01 (driver: MM): plan v3, ownership rebalanced

**Done**
- docs/plan.md v3: SP takes the Diffusion Policy experiment (SP-10, SP-11, SP-12 on issues #11,
  #12, #24) and the imitation write-up (SP-9); ZP owns BC (3 seeds), Diffusion on images and ACT,
  and the GIFs (ZP-6, ZP-5, ZP-8). CLAUDE.md section 12, CODEOWNERS, CONTRIBUTIONS.md owners,
  PLAN.md and the README owner table match. Decision in docs/decisions.md.
- Guides for SP and ZP in `docs/onboarding/` (plan-v3-shradha.md, plan-v3-zeel.md): where things
  stand on 2026-12-01 and each person's plan from today. A snapshot; docs/plan.md stays the plan of
  record.
- Issues rewritten to match v3: #11, #12 and #24 reassigned to SP (SP-10, SP-11, SP-12); #25
  (ZP-8), #28 (SP-9), #20 (SP-6) and #14 (ZP-6) rescoped; "Blocked by" updated on #6, #8, #13 and
  #18.

**Next**
- ZP and SP: review #41 (it changes both your workstreams).
- SP: SP-10 (Colab timing, `scripts/eval_pretrained.sh`), then SP-11.
- ZP: finish #30-#33; ZP-6 with 3 seeds once #35 and #36 merge.
- MM: copy the new P5 row of CLAUDE.md section 1 to the other three repos.

**Blockers**
- This PR is stacked on #29 and merges after it.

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
