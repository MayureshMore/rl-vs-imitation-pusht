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

## 2026-12-01 (driver: MM): SAC, PPO, UCB and the hybrids up for review

**Done**
- Tags `runs/sac` (`8b38f55`) and `runs/sac-env-success` (`48cf88e`) keep the commits the SAC rows
  record reachable after rebase merges.
- This branch rebased onto #29 and opened as a PR (MM-2 analysis, MM-3).
- PPO, 3 seeds x 5M env steps (MM-4, #5) at `main` (`7691ee7`): 0/50 at every checkpoint; its
  exploration collapses before it finds the reward. `reach_goal` shaping (3 seeds) doesn't change
  that. Failure entry and `plots/ppo_exploration.png`; this is the PPO PR, stacked on the SAC PR.
  Rows outside the repo in `runs/ppo/results`.
- Found that shaped runs logged the shaped return as `rollout/ep_rew_mean`; fixed in #44.
- UCB and even split, 3 seeds each (MM-6, #7), 09:40-11:48 at `7691ee7`: UCB found a shaping arm
  in every seed (11-14 of 20 pulls) and reached 0.725 / 0.901 / 0.894 average max reward against
  0.450 / 0.732 / 0.594 for the even split; success at most 3/50. Rows in `runs/ucb/results`.
- Hybrids, 3 seeds each (MM-5, #6), 11:49-14:20 at `7691ee7`: demos in every batch beat plain SAC
  at every step count (0.876 vs 0.778 average max reward at 1M) but stay at 0-2/50; BC→SAC drops
  the BC policy and ends at 0.05. Failure entry; #47 holds the entropy weight during the warmup.
  Rows in `runs/hybrid/results`.
- RL write-up drafted (MM-8, #23): README failure entries, UCB result, interview answers; the
  numbers that must come from `results/SUMMARY.md` stay `TODO(measure)` until the rows land.
- Fixes on `main`-based PRs: #43 (demo buffer with the success bonus), #44 (training logs the env
  return), #47 (entropy weight held during the BC→SAC warmup).

**Next**
- MM: after #35 and #36 merge, add the SAC and `env_success` rows in the new format and switch
  `scripts/compare_shaping.py` and `scripts/plot_hover.py` to `load_evals()`.
- MM: `wandb login`, then `wandb sync` the offline runs for the W&B links.
- MM: once #35 and #36 merge, add all RL rows (SAC, `env_success`, PPO, UCB, hybrids) in the
  final format; then the RL write-up (MM-8, #23).

**Blockers**
- This PR is stacked on #29, which waits on one re-approval.

## 2026-11-30, third session (driver: MM): success bonus tested, barely helps

**Done**
- `env_success`, 3 seeds x 1M: 0/50, 0/50, 3/50 at 1M (plain SAC 0/50 x 3). The bonus can't act
  until SAC succeeds in training, which it rarely does. Failure/fix entry with before/after
  numbers in `docs/failure_analysis.md`; `scripts/compare_shaping.py` makes the table.
- CPU time measured for `env_success`: 7.07 CPU-hours for the 3 seeds (NOTES.md).
- D1 revisited (its condition was met): SAC stays at 1M, no rerun (`docs/decisions.md`).

**Next**
- MM: PPO, 3 seeds (MM-4, #5), now that the machine is free.
- MM: before MM-5, give demo-buffer transitions the shaping terms (now raw `next.reward`).
- MM: `wandb login`, then `wandb sync outputs/sac*_s*/wandb/offline-run-*` in the run's checkout.
- SP-7 and SP-2 before any RL rows go into `results/`.

**Blockers**
- Unchanged: #21, #22 and #29 wait on reviews from ZP and SP.

## 2026-11-30, second session (driver: MM): SAC seeds done, hover confirmed

**Done**
- MM-2 (#3): SAC, 3 seeds x 1M steps, about 2.4 train hours each; success 0/50 at 1M for all
  three. Timing and results are in NOTES.md. D1 is in docs/decisions.md: the budget stays at 1M.
- MM-3 (#4): the curves show SAC hovering at about 80% coverage. `scripts/plot_hover.py` makes
  `plots/sac_hover.png`.

**Next**
- MM: `env_success`, 3 seeds x 1M (running from this branch), then the failure/fix entry.
- MM: `wandb login`, then `wandb sync outputs/sac_s*/wandb/offline-run-*` in the run's checkout to
  get the W&B links.
- SP-7 and SP-2 before the SAC rows go into `results/`. Until then they live outside the repo.

**Blockers**
- Unchanged: #21, #22 and #29 wait on reviews from ZP and SP.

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
