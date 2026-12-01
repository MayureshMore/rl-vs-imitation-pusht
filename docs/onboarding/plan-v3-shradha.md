# P5: Imitation learning vs RL on Push-T

Plan, status and Shradha's tasks. Updated 2026-12-01 for plan v3 ([#41](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/41)).

**Shradha, what changed:** in plan v3 you take the Diffusion Policy experiment (GPU timing
and the pretrained reproduction, training at the demo fractions, the demos-vs-policy analysis
and the imitation write-up), on top of the evaluation you already own. Your next new task is
SP-10 on Colab. Section 9 starts with your plan from today, in order.

- Repo: https://github.com/MayureshMore/rl-vs-imitation-pusht (public; `main` is protected)
- The plan of record is `docs/plan.md` in the repo (v3 in #41, stacked on v2 in #29). This file
  summarises it. If the two ever disagree, `docs/plan.md` wins.

Contents: 1 Project · 2 Team · 3 Where things stand · 4 Milestones · 5 Week by week · 6 Decisions
and cut lines · 7 Compute · 8 Everyone's tasks · 9 Shradha: start here · 10 Interfaces SP owns · 11 Day-to-day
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

## 9. Shradha: start here

### What changed for you

In plan v3 you take the Diffusion Policy experiment, on top of the evaluation you already own:

- **SP-10** ([#11](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/11), was ZP-3): GPU
  timing, reproducing the pretrained Diffusion Policy, and decision D2.
- **SP-11** ([#12](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/12), was ZP-4):
  Diffusion Policy on keypoints at the demo fractions. This is the imitation half of the headline.
- **SP-12** ([#24](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/24), was ZP-7): why
  the policy beats its demos.
- **SP-9** ([#28](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/28)) now includes the
  imitation write-up.
- The GIFs moved from SP-6 to Zeel (ZP-8).

You now own the imitation code those tasks run on (section 2) and the demos interface (section 10).

### Your plan from today

| # | When | What | Details |
|---|---|---|---|
| 1 | Now | Review [#41](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/41) (plan v3): check you agree with your tasks and load. Re-approve [#29](https://github.com/MayureshMore/rl-vs-imitation-pusht/pull/29) if Zeel hasn't | – |
| 2 | Now | Answer MM's reviews: two changes on #35, the `compare` fix on #38. Rebase the next PR after each merge | Section 3 |
| 3 | Now (GPU) | SP-10 timing: 300 steps each of `diffusion` and `diffusion_keypoints` on Colab or Kaggle. Post s/step and the GPU on [#11](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/11) | SP-10 below |
| 4 | W1 (GPU) | SP-10 reproduction: `scripts/eval_pretrained.sh cuda`, then try `lerobot/diffusion_pusht_keypoints` | SP-10 below |
| 5 | End of W1 | D2 with MM: IL steps per run and which fractions fit your GPU quota. For scale, SAC's budget is 1M env steps, about 2.4 train hours per seed on the Mac | SP-10 below |
| 6 | After #35, #36 | SP-4 random floor; then the cross-check with your #38 script once SP-10 has the pretrained model | SP-4 below |
| 7 | After #29 | SP-1 sign-off: a dated protocol entry in `docs/decisions.md` (`sp/docs/eval-signoff`) | – |
| 8 | W2 (GPU) | SP-11: Diffusion Policy on keypoints at 10%, 25% and 100% (50% if D2 allows); score every checkpoint; share the folder | SP-11 below |
| 9 | W2 | SP-5: fill `configs/cost_rates.yaml` with rental prices and their source (MM's decision on #39). SP-6 on the SAC rows once MM's SAC PR lands | Later tasks |
| 10 | End of W2 | SP-8 mid-project check → D3 | Later tasks |
| 11 | W3 | SP-12, SP-8's equal-compute comparison, SP-6 final, SP-9 | Later tasks |

**Also on your list:** review MM's and Zeel's PRs (each PR requests both other people), and
update `docs/handoff.md` at the end of every session.

### What you own

You own two connected things: the Diffusion Policy experiment, and the shared evaluation that
scores every method, with its results files, compute and cost accounting, plots and summary. You
write the README's Imitation, Evaluation and Results sections. Your 12 issues:
[assigned to you](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues?q=is%3Aopen+assignee%3AShradhapujari),
about 18.5 sessions in all, of which SP-2, SP-3, SP-5 and SP-7 are already in review.

### Accounts you need

- **Weights & Biases:** your own account; `scripts/train_il.sh` logs to project
  `rl-vs-imitation-pusht` in your entity.
- **Colab or Kaggle:** a GPU for all Diffusion Policy training and scoring, and the cross-check.
  Check the provider's current quota; the plan doesn't assume a number.
- **Google Drive:** on Colab, the notebook keeps its copy of the repo in
  `MyDrive/rl-vs-imitation-pusht`, so checkpoints survive a disconnect. The checkpoints are under
  `outputs/il/` there. Share that folder read-only with Mayuresh (headline) and Zeel (GIFs).

### The imitation code you now own

Read `pushtbench/demos.py`, `scripts/train_il.sh`, `pushtbench/lerobot_train.py` and
`scripts/eval_il.py`, plus `docs/demo_data.md` and the 2026-11-29 entry in `NOTES.md`. Zeel reviewed
this code in #21 and knows it well; ask her about anything unclear. Make sure you can explain:

- **Demo subsets:** nested subsets of the 206 demos, drawn with seed 0: 10% = 21, 25% = 52,
  50% = 103 and 100% = 206 episodes. Stored in `configs/il/demo_subsets.json` (written by
  `scripts/make_subsets.py`) and read with `episodes_for_frac(frac)`. Every fraction trains for
  the same number of gradient steps.
- **The LeRobot subset bug:** with `--dataset.episodes=[...]`, LeRobot 0.4.4 loads only those
  episodes' frames. Diffusion Policy sets `drop_n_last_frames`, so its batches come from
  `EpisodeAwareSampler`, which yields frame indices of the *full* dataset. Training on the
  21-demo subset crashed with `IndexError: Invalid key: 15714 is out of bounds for size 2436`.
  ACT trained fine.
- **The fix:** `pushtbench/lerobot_train.py` runs `lerobot-train` with a subclass of that sampler
  that maps its indices through the dataset's own `_absolute_to_relative_idx` map. With all
  episodes the map is `None`, so nothing changes. Zeel's regression test is in #30.
- **What the demos show** (`docs/demo_data.md`): replaying each demo matches the recorded
  keypoints within 1 px, and the dataset's reward equals the env's reward. But only 7 of 206 demos
  end above 95% coverage (median 0.897), while the pretrained Diffusion Policy is reported at
  65.4% success. That puzzle is SP-12.
- **`train_il.sh`:** run ID `<policy>_f<frac>_s<seed>`, output in `outputs/il/<run_id>/`, 4
  checkpoints per run. Rerunning the same command resumes from the last checkpoint. Each session
  appends its hours and GPU to `results/il_runs.csv`. Zeel's #31 keeps those hours when Colab
  disconnects; until it merges, a disconnected session's hours are lost, so note them by hand in
  NOTES.md.
- **`eval_il.py`:** scores every saved checkpoint with the shared evaluation. Train hours come
  from `results/il_runs.csv`; a checkpoint at step k is charged k/steps of them. Checkpoints already
  scored are skipped unless you pass `--redo`.

### SP-10: GPU timing and pretrained reproduction ([#11](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/11), P0, W1)

- **Timing (can start now):** open `notebooks/train_il_colab.ipynb` on Colab or Kaggle with a GPU
  runtime.
  - Section 1's timing cell trains 300 steps into a throwaway folder, without W&B. It prints s/step
    and the hours a run would take at 25k, 50k and 100k steps.
  - That cell times Diffusion Policy on images (`diffusion`). The core runs are on keypoints, so
    also time `diffusion_keypoints` by changing the policy name in the cell.
  - Write the s/step and the GPU in `NOTES.md`.
- **Reproduce the pretrained model:** run `scripts/eval_pretrained.sh cuda` on the GPU.
  - It converts `lerobot/diffusion_pusht` once to LeRobot 0.4's format (about 1 GB download), runs
    the shared 50-episode evaluation and saves a success GIF and a failure GIF.
  - It counts as reproduced if success lands in about 52-78%. The model card reports 65.4% over
    500 episodes, and 50 episodes give about ±13 points.
- **Keypoint checkpoint:** try `lerobot/diffusion_pusht_keypoints`. Its `eval_info.json` reports
  71.0% over 500 episodes. Its config uses an older LeRobot format, so whether 0.4.4 can load it is
  still unknown. Write down whether it loads in `docs/decisions.md`.
- **Decision D2 (end of W1):** the IL steps per run and how many fractions fit the GPU quota (at
  least 10%, 25%, 100%). Record it in `docs/decisions.md`.
- **Done when:** s/step and the GPU are in `NOTES.md`; the reproduction row is in the results
  files; whether the keypoint checkpoint loads and D2 are in `docs/decisions.md`; you can explain
  the subset bug and its fix.

### SP-4: random floor, then the cross-check ([#18](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/18), P0, W1-W2)

- **Floor:** `python -m pushtbench.evaluate --policy random --method random --family baseline`,
  after #35 and #36 so the row has its final format.
- **Cross-check:** your `scripts/crosscheck_lerobot_eval.py` (#38). The start-state half already
  shows 0.0 px difference. The second half needs SP-10's converted pretrained model and a GPU:
  run `lerobot-eval` on seeds 1000-1049 and compare episode by episode. Before that, fix `compare`
  to read the `per_task` layout `lerobot-eval` actually writes (MM's review on #38).
- **Done when:** the random row is in the results files and the per-episode agreement is written
  up in `docs/eval_protocol.md`.

### SP-11: Diffusion Policy on keypoints at demo fractions ([#12](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/12), P0, W2)

- **The notebook:** switch its main cells to `diffusion_keypoints`. Today they train `diffusion`
  on images, and keypoints is an optional cell; the image runs become the optional cells (Zeel's
  ZP-5 uses them).
- **Training:** one run per fraction with the same `STEPS` for all (from D2), for example
  `!bash scripts/train_il.sh diffusion_keypoints 0.10 {STEPS}` in a notebook cell. 10%, 25% and
  100% are required; 50% only if D2 allows.
- **Scoring:** score every checkpoint on the GPU with `python scripts/eval_il.py --all`.
- **Results:** bring them back with the notebook's last section, which zips `results/`,
  `media/gifs/` and `plots/`. Commit them on an `sp/exp/...` branch. The hours are already in
  `results/il_runs.csv`.
- **Sharing:** share the checkpoint folder read-only with Mayuresh and Zeel.
- **Done when:** every checkpoint is scored on the GPU, the rows are in the results files, the
  hours are in `results/il_runs.csv` and the folder is shared.

### Later tasks

- **SP-5, compute and cost** ([#19](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/19),
  P1): the code is #39. MM's decision there: rental prices for comparable hardware, priced by what
  each run used (a 2-vCPU instance for CPU runs, a T4 instance for GPU runs), with the price page
  and date as the source in `docs/decisions.md`.
- **SP-6, results pipeline on real data**
  ([#20](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/20), P0): plots and
  `results/SUMMARY.md`, regenerated from `results/` only; README tables pasted from `SUMMARY.md`.
  The GIFs are now Zeel's (ZP-8).
- **SP-8, statistics and the mid-project check**
  ([#27](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/27), P1): mean ± sd over
  seeds with intervals; every method at equal env steps and equal train hours ("does a hybrid beat
  both?"); at the end of W2, seeds stuck at 0 or hovering under 95% coverage, which feeds D3.
  `python scripts/plot_hover.py --method <method>` (on MM's SAC branch) draws the hover check.
- **SP-12, why does the policy beat its demos?**
  ([#24](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/24), P1): compare episode
  length and final coverage of your Diffusion rollouts (`results/eval_details/`) with the demos
  (`results/demo_check.json`, from Zeel's #32; `scripts/check_demos.py` regenerates it in under a
  minute). The hypothesis in `docs/demo_data.md`: the policy keeps making small corrections for up
  to 300 steps, while the humans stopped early. SAC also stops short of 95% (it holds about 80%),
  so how humans, SAC and Diffusion Policy each behave near the goal is a good point for the
  write-up. Write the finding, or its absence, in `docs/demo_data.md`.
- **SP-9, imitation and evaluation write-up**
  ([#28](https://github.com/MayureshMore/rl-vs-imitation-pusht/issues/28), P0): the README's
  Imitation, Evaluation and Results sections; imitation entries in "What failed and how I fixed
  it"; `docs/failure_analysis.md` assembled from everyone's entries; your resume bullets, only from
  what `CONTRIBUTIONS.md` credits you with and numbers from `results/`; the five questions in
  `docs/interview_prep.md`.

### Who to ask

- **Mayuresh (MM):** scope, decisions, merges, GitHub settings; the RL runs and their timing; the
  hybrids that use your demos interface (MM-5 uses `load_bc_pairs` and `load_demo_transitions`).
- **Zeel (ZP):** the imitation code she reviewed, the Colab disconnect fix (#31), the demo check
  (#32) and the subset regression test (#30); BC results for the comparison.

## 10. Interfaces SP owns

Frozen since 2026-11-29 and pinned by `tests/test_interfaces.py`. Changing one needs one PR that
updates `docs/plan.md` section 2 and the test together, reviewed by everyone who uses it.

- **2.2 Demos (`pushtbench/demos.py`), new to you in v3, used by MM's hybrids and Zeel's BC:**
  - `episodes_for_frac(frac) -> list[int]` reads `configs/il/demo_subsets.json`
    (`{"dataset", "seed", "counts": {"0.10": 21, ...}, "subsets": {"0.10": [episode ids], ...}}`).
    Subsets are nested; a fraction not in the file raises `KeyError`.
  - `load_bc_pairs(episodes) -> (obs (N,18), actions (N,2), n_episodes)`: every frame.
  - `load_demo_transitions(episodes) -> DemoTransitions(obs, actions, next_obs, rewards, dones,
    episode_index, n_episodes)`: the last frame of each episode is dropped; `dones` marks success
    only.
- **2.3 Policy adapter (`pushtbench/policies.py`):** `obs`, `reset()`, `act(raw_obs) -> np.float32
  (2,)` in env pixels. Implementations: `SB3Policy` (MM), `LeRobotPolicy` (your Diffusion Policy;
  Zeel's image and ACT runs), `BCPolicy` (Zeel's BC), `RandomPolicy`.
- **2.4 Evaluation call (`pushtbench/evaluate.py`):** `run_episodes(...)` and
  `evaluate_and_log(policy, meta)`; per-episode details in
  `results/eval_details/<run_id>__<step>.json`.
- **2.5 Result files:** `evals` rows (one file per run after #35; columns append-only, plus the
  provenance columns from #36); `results/il_runs.csv`, written by `train_il.sh` (yours now), one row
  per training session: `timestamp, run_id, policy, dataset, demo_frac, n_demos, steps, batch_size,
  seed, device, session_hours, output_dir`; `results/ucb_log.csv`, written by MM's `run_ucb.py`.
- **Run IDs:** `<method>[_f<demo_frac>]_s<seed>`, for example `sac_s0` or
  `diffusion_keypoints_f0.25_s0`. LeRobot checkpoints: `outputs/il/<run_id>/checkpoints/<step>/pretrained_model/`.

## 11. Day-to-day rules (from CLAUDE.md)

**Every work session**

- Before starting: read `CLAUDE.md`, `docs/STATUS.md`, `docs/handoff.md` and your open issues.
- At the end: update `docs/handoff.md` (done, next, blockers), commit it and push.

**Branches**

- Name them `sp/<type>/<short-desc>`, for example `sp/exp/diffusion-fractions`.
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
  `git commit --author="Shradha Pujari <your email>"`.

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
