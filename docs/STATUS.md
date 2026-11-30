# Status

Updated by the lead (MM) before each weekly sync.

## Week of 2026-11-23

**Done**
- Repo scaffold: shared evaluation, RL/imitation/hybrid/bandit entry points, tests, smoke runs of
  every entry point (no experiment results yet).
- Demo/simulator checks (docs/demo_data.md); LeRobot demo-subset bug found and worked around.
- Team setup files; docs/plan.md approved by the lead (2026-11-29).

**Next week**
- Merge team setup and the interfaces PR.
- Reproduce the pretrained Diffusion Policies; start SAC seeds; first Diffusion runs on Colab.

**Blockers**
- Team-wide placeholders still open: Hugging Face org, W&B team (P5 works without them).

**Risks**
- GPU quota for Diffusion runs (TODO(measure) s/step on the Colab GPU).
- Wall-clock CPU hours are inflated when the laptop is shared with other jobs.
- Team start order says P5 starts after P2's M3.
- `main` has no GitHub branch protection while the repo is private on the free plan; the merge
  rules hold by convention (docs/decisions.md).
