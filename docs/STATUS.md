# Status

Updated by the lead (MM) before each weekly sync.

## Week of 2026-11-23

**Done**
- Repo scaffold: shared evaluation, RL/imitation/hybrid/bandit entry points, tests, smoke runs of
  every entry point (no experiment results yet).
- Demo/simulator checks (docs/demo_data.md); LeRobot demo-subset bug found and worked around.
- Team setup files; docs/plan.md v1 approved, then replanned as v2 (2026-11-29): about 12
  sessions per person, by week, with priorities and cut lines.

**Next week (W0, then W1 of docs/plan.md v2)**
- W0: ZP and SP accept the invite, own their code (#9, #15) and review #21 and #22; MM merges both.
- W1: MM starts the SAC seeds (#3, D1); ZP times the GPU and reproduces the pretrained policy (#11,
  D2); SP makes the results files merge cleanly and adds provenance columns (#26, #16) before
  anyone commits results.

**Blockers**
- Team-wide placeholders still open: Hugging Face org, W&B team (P5 works without them).

**Risks**
- GPU quota for Diffusion runs (TODO(measure) s/step on the Colab GPU).
- Wall-clock CPU hours are inflated when the laptop is shared with other jobs.
- Team start order says P5 starts after P2's M3.
- `main` has no GitHub branch protection while the repo is private on the free plan; the merge
  rules hold by convention (docs/decisions.md).
