"""Weights & Biases helpers. Every training script logs to the same project.

Mode comes from --wandb, else $WANDB_MODE, else "online". Use "offline" on a laptop without
a login and `wandb sync outputs/<run>/wandb/offline-run-*` later; "disabled" for smoke tests.

Run names follow the team rule `<initials>-<experiment>-s<seed>` (CLAUDE.md section 5), with the
initials from $PUSHTBENCH_INITIALS (put it in your .env). The W&B run *id* stays the run ID, so a
resumed run keeps logging to the same W&B run.
"""

from __future__ import annotations

import os
import re

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "rl-vs-imitation-pusht")


def wandb_run_name(run_id: str, initials: str | None = None) -> str:
    """`sac_s0` -> `mm-sac-s0`, `diffusion_keypoints_f0.25_s1` -> `zp-diffusion_keypoints_f0.25-s1`."""
    initials = (initials or os.environ.get("PUSHTBENCH_INITIALS", "")).strip().lower()
    if not initials:
        raise ValueError(
            "set PUSHTBENCH_INITIALS (mm, zp or sp) so W&B run names follow <initials>-<experiment>-s<seed>"
        )
    experiment_and_seed = re.sub(r"_s(\d+)$", r"-s\1", run_id)
    return f"{initials}-{experiment_and_seed}"


def init_wandb(
    run_id: str,
    group: str,
    config: dict,
    mode: str | None = None,
    sync_tensorboard: bool = False,
    out_dir: str | None = None,
):
    mode = mode or os.environ.get("WANDB_MODE") or "online"
    if mode == "disabled":
        return None
    import wandb

    return wandb.init(
        project=WANDB_PROJECT,
        entity=os.environ.get("WANDB_ENTITY") or None,
        name=wandb_run_name(run_id),
        id=run_id,
        resume="allow",
        group=group,
        config=config,
        mode=mode,
        sync_tensorboard=sync_tensorboard,
        dir=out_dir,
    )


def log_wandb(run, metrics: dict, step: int | None = None) -> None:
    if run is not None:
        run.log(metrics, step=step)


def finish_wandb(run) -> None:
    if run is not None:
        url = getattr(run, "url", None)
        run.finish()
        if url:
            print(f"W&B run: {url}")
