"""Weights & Biases helpers. Every training script logs to the same project.

Mode comes from --wandb, else $WANDB_MODE, else "online". Use "offline" on a laptop without
a login and `wandb sync outputs/<run>/wandb/offline-run-*` later; "disabled" for smoke tests.
"""

from __future__ import annotations

import os

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "rl-vs-imitation-pusht")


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
        name=run_id,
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
