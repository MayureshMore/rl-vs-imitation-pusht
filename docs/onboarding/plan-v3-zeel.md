# P5: Imitation learning vs RL on Push-T

Plan, status and Zeel's tasks. Updated 2026-12-01 for plan v3 ([#41](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/41)).

**Zeel, what changed:** in plan v3 the Diffusion Policy experiment moves to Shradha, next to
the evaluation that scores it, so no core task waits on a hand-off between the two of you. You
own the baselines and extras: plain BC at the demo fractions with 3 seeds, Diffusion Policy on
images and ACT, and the GIFs for every method. Your finished work stays credited to you.
Section 9 starts with your plan from today.

- Repo: https://github.com/MayureshMore/rl-vs-imitation-pusht (public; `main` is protected)
- The plan of record is `docs/plan.md` in the repo (v3 in #41, stacked on v2 in #29). This file
  summarises it. If the two ever disagree, `docs/plan.md` wins.

Contents: 1 Project · 2 Team · 3 Where things stand · 4 Milestones · 5 Week by week · 6 Decisions
and cut lines · 7 Compute · 8 Everyone's tasks · 9 Zeel: start here · 10 Code ZP owns · 11 Day-to-day
rules

---

## 1. The project

**Question:** on Push-T, how does imitation learning from human demos compare with reinforcement
learning from reward? Push-T is a simulated task: a 2-D point agent pushes a T-shaped block onto a
target. The comparison uses the same observations and one shared evaluation.

- **Core comparison (P0, never cut):**
  - Diffusion Policy trained on 10%, 25% and 100% of the 206 human demos (50% too if GPU time
    allows).
  - It is compared with SAC, run with 3 seeds.
  - Both methods see the same keypoint observations: the T's corners plus the agent position.
- **One shared evaluation for everything:**
  - 50 episodes on seeds 1000-1049.
  - Success = the environment's own `is_success` flag (goal coverage > 95%).
  - Each success rate is reported with a 95% Wilson interval.
- **Extras added by the lead (P1/P2; these are cut first if we fall behind):**
  - PPO and plain behaviour cloning.
  - Two hybrids: BC→SAC, and SAC with demos in its replay buffer.
  - A UCB bandit that chooses among 4 reward-shaping variants.
  - Diffusion Policy and ACT on images.
- **Stack:** gym-pusht, LeRobot 0.4.4, Stable-Baselines3, Weights & Biases.
- **Hardware:** RL on Mayuresh's Mac (CPU). BC on CPU. Diffusion Policy on a Colab or Kaggle GPU.

## 2. Team and ownership (plan v3, 2026-12-01)

| Person | GitHub | Owns in P5 | Code paths |
|---|---|---|---|
| Mayuresh More (MM), lead | `MayureshMore` | RL: SB3 wrapper and SAC with 3 seeds, plus PPO, the hybrids and UCB. Also scope, decisions and merges | `pushtbench/envs.py`, `rl.py`, `train_rl.py`, `ucb.py`, `run_ucb.py`, `configs/rl/`, `configs/hybrid.yaml`, `configs/ucb.yaml` |
| Shradha Pujari (SP) | `Shradhapujari` | Imitation and evaluation: Diffusion Policy at the demo fractions (GPU), the shared evaluation, compute and cost accounting, the results pipeline and plots | `pushtbench/demos.py`, `lerobot_train.py`, `scripts/train_il.sh`, `eval_il.py`, `eval_pretrained.sh`, `make_subsets.py`, `check_demos.py`, `configs/il/`, `notebooks/`, `docs/demo_data.md`; `pushtbench/evaluate.py`, `policies.py`, `results.py`, `tracking.py`, `scripts/plot_results.py`, `run_seeds.sh`, `docs/eval_protocol.md`, `results/`, `plots/` |
| Zeel Patel (ZP) | `zeelpatel2` | Baselines and extras: plain BC at the demo fractions, Diffusion Policy on images and ACT, the GIFs for every method | `pushtbench/bc.py`, `scripts/make_gifs.py` |

**What changed in v3:** the Diffusion Policy experiment moved from ZP to SP, next to the evaluation
that scores it. In v2, three core steps waited on hand-offs between ZP and SP (the pretrained model
to the cross-check, the Diffusion runs to the results pipeline, the imitation write-up to the
headline). In v3 none do. Work done before v3 stays credited to whoever did it
(`CONTRIBUTIONS.md`). The decision is in `docs/decisions.md` (2026-12-01).

**Reviews:** each PR requests both other people, and the first approval merges it. A PR that
changes an interface (section 10) also needs a review from the owner of every workstream that uses
it.

## 3. Where things stand (2026-12-01)

**Results so far (MM, on branch `mm/exp/sac-seeds`, details in its `NOTES.md`):**

- SAC, 3 seeds x 1M env steps, about 2.4 train hours per seed on the Mac: 0/50 success at 1M for
  every seed. SAC pushes the T to about 80% coverage and holds it there instead of finishing (the
  "hover" the plan predicted).
- The fix tried, a success bonus (`env_success`): 0/50, 0/50 and 3/50. It barely helps, because
  SAC rarely succeeds during training, so the bonus rarely applies.
- D1 is decided: 1M env steps per seed (revisited 2026-11-30 and kept).
- These rows wait outside the repo until the final results format (SP-7, SP-2) merges.
- No imitation runs on a GPU yet.

**Merged into `main`:** #21 (team setup and all the code) and #22 (interfaces pinned by tests).

**Open PRs:**

| PR | By | What | State on 2026-12-01 |
|---|---|---|---|
| [#29](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/29) | MM | Plan v2 | CI green; needs one re-approval (its approval was dismissed when it moved to `main`) |
| [#41](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/41) | MM | Plan v3 (this split) | Review requested from ZP and SP; stacked on #29 |
| [#30](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/30) | ZP | ZP-2 regression test | Approved by SP; needs a rebase onto `main` |
| [#31](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/31) | ZP | Training hours across Colab disconnects | Changes requested by SP |
| [#32](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/32) | ZP | ZP-1 demo check | Approved by SP; lint fails on the JSON's missing final newline (rerun `check_demos.py` after #34, or let pre-commit add it); waits on #29 |
| [#33](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/33) | ZP | BC seed 0 at four fractions (draft) | Rerun from a clean tree after #35 and #36 |
| [#34](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/34) | SP | Results JSON newline; forward slashes in `rel()` | MM's review: looks good |
| [#35](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/35) | SP | SP-7: one results file per run | MM asked for two changes |
| [#36](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/36) | SP | SP-2: provenance columns | Stacked on #35 |
| [#37](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/37) | SP | SP-3: W&B run names | MM's review: looks good |
| [#38](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/38) | SP | SP-4: `lerobot-eval` cross-check script | MM found one bug in `compare` |
| [#39](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/39) | SP | SP-5: compute and cost | Stacked on #36; cost basis decided in MM's review |
| [#40](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/40) | SP | CPU model in the `device` column | MM's review: looks good |

Each of SP's PRs adds a line in the same place in `CONTRIBUTIONS.md`, so after each merge the
next one needs a quick rebase.

## 4. Milestones

| # | Milestone | Week | Owners | Depends on |
|---|---|---|---|---|
| M0 | Team setup merged (#21) | W0 | MM; ZP and SP review | – |
| M1 | Interfaces agreed and pinned by tests (#22) | W0 | MM; ZP and SP approve | M0 |
| M2 | Baselines and plumbing: timing on both machines, pretrained Diffusion Policy reproduced, random-policy floor, evaluator cross-checked against `lerobot-eval`, provenance columns, results files that merge cleanly | W1 | MM, SP | M1 |
| M3 | Core comparison: SAC with 3 seeds vs Diffusion Policy on keypoints at 3-4 demo fractions, scored and plotted by the shared pipeline | W2 | MM, SP | M2 |
| M4 | Extras (P1, then P2) | W2-W3 | MM, ZP; SP analyses | M3 |
| M5 | Write-up: summary table, plots, GIFs, failure analysis, README headline, everyone's own section | W3 | all | M3 |

**Week numbering:** weeks count from the P5 start. The team start order puts that after P2's M3.

## 5. Week by week

| Week | MM | SP | ZP |
|---|---|---|---|
| W0 onboarding | Merge #21 and #22 after reviews; assign issues; update STATUS | SP-1; review #21 and #22 | ZP-1; review #21 and #22 |
| W1 baselines and plumbing | MM-2: time SAC → D1; SAC seeds (overnight) | SP-7 and SP-2 first; SP-3; SP-10 GPU timing and pretrained reproduction → D2; SP-4 random floor, cross-check once SP-10 has the pretrained model | ZP-2; ZP-1's demo check |
| W2 core comparison | SAC seeds finish; MM-3; MM-4 PPO | SP-11 Diffusion Policy on keypoints (GPU); SP-4 cross-check; SP-6 on the first results; SP-5; SP-8 mid-project check → D3 | ZP-6 BC, 3 seeds |
| W3 extras and write-up | MM-5, MM-6; MM-8; MM-7 last | SP-12; SP-8 equal-compute comparison; SP-6 final; SP-9 | ZP-5 if D3 allows; ZP-8 |
| End of W3 | All three: a 30-minute session where each person explains their workstream to the other two | | |

**Estimated load (planning estimates, not measurements):** SP about 18.5 sessions, MM 11, ZP 6.5.

## 6. Decisions and cut lines

| # | When | Who | Decides |
|---|---|---|---|
| D1 | early W1 | MM | RL step budget per seed. **Decided: 1M env steps per seed, about 2.4 train hours each; revisited 2026-11-30 and kept** |
| D2 | end of W1 | SP | IL steps per run, and how many demo fractions fit the GPU quota (at least 10%, 25%, 100%) |
| D3 | end of W2 | MM, using SP-8's mid-project check | Which P1 and P2 extras go ahead in W3 |

**If we fall behind, cut in this order:** ACT → Diffusion Policy on images at several fractions →
the 50% fraction → PPO → UCB → one of the two hybrids.

**Never cut (P0):** SAC with 3 seeds; Diffusion Policy on keypoints at 3 fractions; the shared
evaluation and its cross-check; the plots; the headline.

## 7. Compute

- **CPU:** RL runs overnight on Mayuresh's otherwise idle Mac, because train hours are wall-clock
  time. BC runs are short (about a minute each) and run on Zeel's own machine.
- **GPU:** each person uses their own Colab or Kaggle account. SP trains and scores Diffusion
  Policy and runs the `lerobot-eval` cross-check. ZP runs the P2 image and ACT runs and makes the
  imitation GIFs.
- **Checkpoints:** never committed (git-ignored). SP keeps the Diffusion Policy checkpoints in one
  Drive folder, shared read-only with MM (headline) and ZP (GIFs). MM shares the RL final
  checkpoints (small `.zip` files) with ZP for the RL GIFs.
- **W&B:** each person logs to project `rl-vs-imitation-pusht` in their own account, until the team
  creates a W&B team. Run names are `<initials>-<experiment>-s<seed>` once SP-3 (#37) merges; set
  `PUSHTBENCH_INITIALS` in your environment then.

## 8. Everyone's tasks

P0 = needed for the answer · P1 = lead extras that strengthen it · P2 = nice to have. Sessions
are planning estimates.

### MM: lead, RL

| ID | Issue | Task | P | Week | Blocked by |
|---|---|---|---|---|---|
| MM-2 | [#3](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/3) | SAC: time it, then 3 seeds. **Runs done; rows wait for the results format** | P0 | W1-W2 | MM-1 |
| MM-3 | [#4](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/4) | Check the "hover under 95%" prediction. **Confirmed; the `env_success` fix barely helps** | P0 | W2 | MM-2 |
| MM-4 | [#5](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/5) | PPO, 3 seeds | P1 | W2 | MM-2 (machine time) |
| MM-5 | [#6](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/6) | Hybrids: BC→SAC, and SAC with demos in every batch; 3 seeds each | P1 | W3 | MM-2 |
| MM-6 | [#7](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/7) | UCB vs an even split over 4 reward-shaping variants, 3 seeds | P1 | W3 | MM-2 |
| MM-8 | [#23](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/23) | RL write-up | P0 | W3 | MM-2 |
| MM-7 | [#8](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/8) | README headline and final review (last task of the project) | P0 | W3 | MM-8, SP-9 |

### SP: imitation and evaluation

| ID | Issue | Task | P | Week | Blocked by | Sessions |
|---|---|---|---|---|---|---|
| SP-1 | [#15](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/15) | Own the evaluation code; protocol sign-off | P0 | W0 | MM-0 | 1 |
| SP-7 | [#26](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/26) | Results files that merge cleanly (#35) | P0 | W1 | SP-1 | 1 |
| SP-2 | [#16](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/16) | Provenance columns (#36) | P0 | W1 | MM-1 | 1 |
| SP-3 | [#17](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/17) | W&B run names; one link per person (#37) | P1 | W1 | MM-1 | 0.5 |
| SP-10 | [#11](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/11) | GPU timing; reproduce the pretrained Diffusion Policy; D2 (was ZP-3) | P0 | W1 | MM-1, SP-7 | 2 |
| SP-4 | [#18](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/18) | Random floor; cross-check against `lerobot-eval` (#38) | P0 | W1-W2 | SP-10 | 2 |
| SP-11 | [#12](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/12) | Diffusion Policy on keypoints at 10%, 25%, 100% (50% if D2 allows) (was ZP-4) | P0 | W2 | SP-10 | 3 |
| SP-5 | [#19](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/19) | Compute and cost accounting (#39) | P1 | W2 | SP-2 | 1.5 |
| SP-6 | [#20](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/20) | Results pipeline on real data (plots, `SUMMARY.md`) | P0 | W2-W3 | MM-2, SP-11 | 1.5 |
| SP-8 | [#27](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/27) | Statistics and the mid-project check | P1 | W2-W3 | SP-6 | 2 |
| SP-12 | [#24](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/24) | Why does the policy beat its demos? (was ZP-7) | P1 | W3 | SP-11 | 1 |
| SP-9 | [#28](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/28) | Imitation and evaluation write-up | P0 | W3 | SP-6, SP-11 | 1.5 |

### ZP: baselines and extras

| ID | Issue | Task | P | Week | Blocked by | Sessions |
|---|---|---|---|---|---|---|
| ZP-1 | [#9](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/9) | Review the imitation code; rerun the demo check (#32) | P0 | W0 | MM-0 | 1 |
| ZP-2 | [#10](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/10) | Regression test for the LeRobot subset fix; upstream decision (#30) | P1 | W1 | ZP-1 | 1 |
| ZP-6 | [#14](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/14) | Plain BC at the same fractions, 3 seeds (CPU) | P1 | W2 | SP-7, SP-2 | 1 |
| ZP-5 | [#13](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/13) | Diffusion Policy on images; ACT on 100% | P2 | W3 | SP-11, D3 | 2 |
| ZP-8 | [#25](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/25) | Baselines write-up and the GIFs for every method | P1 | W3 | ZP-6, SP-11 | 1.5 |

---

## 9. Zeel: start here

### What changed for you

In plan v3 the Diffusion Policy experiment moves to Shradha, next to the evaluation that scores it:
ZP-3, ZP-4 and ZP-7 are now SP-10, SP-11 and SP-12 (same issues, #11, #12 and #24), and the
imitation write-up is part of SP-9. You own the baselines and extras:

- **ZP-6** ([#14](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/14)): plain BC at
  the demo fractions, now with 3 seeds per fraction (team rule: learning results need at least 3
  seeds).
- **ZP-5** ([#13](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/13)): Diffusion
  Policy on images and ACT, if D3 allows.
- **ZP-8** ([#25](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/25)): the baselines
  write-up, and the GIFs for every method (moved here from SP-6).

Your finished work stays yours and stays credited to you in `CONTRIBUTIONS.md`: the review of the
imitation code, the demo check (#32), the subset regression test (#30), the Colab train-hours fix
(#31) and the BC runs (#33).

### Your plan from today

| # | When | What | Details |
|---|---|---|---|
| 1 | Now | Review [#41](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/41) (plan v3). Re-approve [#29](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/29) (plan v2): its approval was dismissed when it moved to `main` | – |
| 2 | Now | Rebase #30 onto `main`; fix #31 as Shradha asked | Finishing your open PRs, below |
| 3 | Now (Windows) | Run `pytest -q tests/test_evaluate.py tests/test_interfaces.py` on #34's branch, as MM asked in his review there, and comment the result | – |
| 4 | After #29 and #34 | #32: rebase, then rerun `python scripts/check_demos.py` (or let pre-commit add the final newline) so lint passes | Below |
| 5 | After #35 and #36 | ZP-6: BC at 10%, 25%, 50% and 100%, seeds 0, 1 and 2, from a clean tree. This replaces #33's seed-0 rows | ZP-6 below |
| 6 | W3 | ZP-8: GIFs for every method, once the checkpoints exist; then your write-up | ZP-8 below |
| 7 | W3, if D3 allows | ZP-5: Diffusion Policy on images; ACT on 100% | ZP-5 below |

**Also on your list:** review MM's and Shradha's PRs (each PR requests both other people), and
update `docs/handoff.md` at the end of every session.

### What you own

Plain BC at the demo fractions, Diffusion Policy on images and ACT, and the GIFs for every method,
plus the README section on them. Code: `pushtbench/bc.py` and `scripts/make_gifs.py`. Your 5 open
issues:
[assigned to you](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues?q=is%3Aopen+assignee%3Azeelpatel2),
about 6.5 sessions in all, of which ZP-1 and ZP-2 are already in review. Nothing on the critical path
waits on your tasks, so you can fit them around your other projects.

### Accounts you need

- **Weights & Biases:** your own account, project `rl-vs-imitation-pusht`.
- **Colab or Kaggle:** a GPU for ZP-5 and for the Diffusion Policy GIFs.
- **Google Drive:** read access to Shradha's checkpoint folder (she shares it after SP-11).

### Finishing your open PRs

- **#30 (base `main`):** it still carries the old copies of #21's commits. Drop them with
  `git fetch origin && git rebase --onto origin/main bf3842a zp/test/subset-sampler`, then
  `git push --force-with-lease`. Only your own commits remain.
- **#31, #32, #33 (base `mm/docs/replan`):** when #29 merges, GitHub moves them to `main`. Then
  rebase each with `git rebase --onto origin/main 8b38f55 <branch>` and force-push with a lease.
  `8b38f55` is the old tip of `mm/docs/replan` they were built on.
- **#31:** Shradha's review: the resume fallback can pick a half-written checkpoint folder, because
  LeRobot writes `training_state/` last. One way to fix it: pick the newest folder that has both
  `pretrained_model/` and `training_state/`.
- **#33:** keep the `bc.py` path fix if #34 hasn't merged; after #34, `rel()` already writes
  forward slashes, so the `.replace("\\", "/")` can go. The seed-0 rows came from an uncommitted
  change (`8b38f55-dirty`), so they get rerun in ZP-6.

### ZP-6: plain BC at the same fractions, 3 seeds ([#14](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/14), P1, W2)

- **When:** after #35 (one results file per run) and #36 (provenance columns) merge, so the rows
  have their final format.
- **Run:** from a clean tree (`git status` shows nothing to commit, so `git_commit` has no
  `-dirty`), for each fraction in 0.10, 0.25, 0.50, 1.00 and each seed in 0, 1, 2:
  `python -m pushtbench.bc --demo-frac <frac> --seed <seed>`. Each run is about a minute on CPU.
- **Commit** the rows and per-episode files on a `zp/exp/...` branch.
- **Done when:** 3 seeds per fraction are in the results files.
- **For your write-up:** BC is the simplest imitation baseline. It regresses actions with MSE, so
  where the demos go around the T both ways, it can average the two and drive into the T's corner.
  Diffusion Policy models both ways. The GIFs (ZP-8) show whether that happens here.

### ZP-5: Diffusion Policy on images; ACT on 100% ([#13](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/13), P2, W3)

- **When:** only if decision D3 says the GPU budget allows it. It's first in the cut order.
- **Setup:** Shradha's notebook and `scripts/train_il.sh` from SP-11 (the image runs are its
  optional cells).
- **Images:** `scripts/train_il.sh diffusion <frac>` at the same fractions and steps as SP-11.
- **ACT:** `scripts/train_il.sh act 1.00`. It runs with 16-action chunks and 8 action steps, to
  match Diffusion Policy's horizon.
- **Scoring:** `python scripts/eval_il.py --all` on the GPU.
- **Done when:** the rows are in the results files.

### ZP-8: baselines write-up and the GIFs ([#25](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/25), P1, W3)

- **GIFs:** `python scripts/make_gifs.py` makes one success and one failure GIF per method from
  each method's final checkpoint (seed 0), and prints the README table. `python scripts/make_gifs.py
  bc diffusion_keypoints` does just those two.
  - It loads the checkpoint at the path in the row's `checkpoint` column, relative to the repo. So
    put the checkpoints there first: the Diffusion ones from Shradha's Drive folder (run on a GPU),
    the SAC and PPO `final.zip` files from Mayuresh. BC checkpoints are your own.
  - Fill the table's "why it failed" column by watching the failure GIFs.
- **Write-up:**
  - The README section on BC and the extras.
  - Their entries in "What failed and how I fixed it" (symptom → cause → fix → before/after
    number).
  - Your resume bullets, only from what `CONTRIBUTIONS.md` credits you with and numbers from
    `results/`.
  - The five questions in `docs/interview_prep.md`: your workstream in depth, the other two at a
    high level.

### Who to ask

- **Mayuresh (MM):** scope, decisions, merges, GitHub settings; the RL checkpoints for the GIFs.
- **Shradha (SP):** the shared evaluation and results format, the demos interface (`demos.py`, used
  by your BC), the Diffusion checkpoints and the notebook.

## 10. Code ZP owns, and the interfaces it uses

- **`pushtbench/bc.py`:** an MLP trained with MSE on keypoint observations (`load_bc_pairs` from
  the demos interface), scored with the shared evaluation through `BCPolicy`.
- **`scripts/make_gifs.py`:** writes `media/gifs/<method>_{success,failure}.gif` and
  `media/gifs/index.json`, and prints the README table.
- **Interfaces you use** (owned by SP, frozen since 2026-11-29 and pinned by
  `tests/test_interfaces.py`; changing one needs a PR reviewed by everyone who uses it):
  - 2.2 Demos: `episodes_for_frac(frac)` (nested subsets: 10% = 21, 25% = 52, 50% = 103, 100% =
    206 episodes) and `load_bc_pairs(episodes) -> (obs (N,18), actions (N,2), n_episodes)`.
  - 2.3 Policy adapter: `BCPolicy` implements `obs`, `reset()` and `act(raw_obs)` in env pixels.
  - 2.4 Evaluation: `evaluate_and_log(policy, meta)` writes one row and the per-episode file.
- **Run IDs:** `bc_f<frac>_s<seed>`, for example `bc_f0.25_s1`.

## 11. Day-to-day rules (from CLAUDE.md)

**Every work session**

- Before starting: read `CLAUDE.md`, `docs/STATUS.md`, `docs/handoff.md` and your open issues.
- At the end: update `docs/handoff.md` (done, next, blockers), commit it and push.

**Branches**

- Name them `zp/<type>/<short-desc>`, for example `zp/exp/bc-seeds`.
- Start them from `main`.
- Never commit to `main`; GitHub blocks it anyway.

**Commits**

- Format:

  ```
  <type>(<scope>): <summary>

  <what changed and why>

  Refs: #<issue>
  ```

- Commit small steps, at least 3 times a week.
- Run `pytest -q` and `pre-commit run --all-files` before every commit.
- If you work on Mayuresh's machine, set yourself as the author of each commit with
  `git commit --author="Zeel Patel <your email>"`.

**Pull requests**

- One issue per PR, under about 400 changed lines.
- Open it from your own GitHub account.
- Describe what changed, why, how you tested it, and where the results are (`results/` paths, W&B
  run IDs).
- Request both other people as reviewers; the first approval merges it. A PR that touches an
  interface also needs the owner of every workstream that uses it.
- To merge, a PR needs CI green and 1 approval, and is merged with **Rebase and merge**. A new push
  dismisses earlier approvals.

**Results**

- Never type a number by hand. Results come from scripts that write to `results/`.
- Anything not measured yet is `TODO(measure)`.

**Never commit**

- Secrets; they go in `.env`.
- Videos, datasets, checkpoints or W&B folders.

**Credit**

- Add your work to `CONTRIBUTIONS.md` in each PR.
- Resume bullets come only from what that file credits you with.
