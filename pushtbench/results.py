"""Results bookkeeping shared by every method: one CSV row per evaluation.

`results/evals/<run_id>.csv` (one file per run, all its evaluations) is the single source of truth
for the plots and the summary table. One file per run means two branches that each add results
never touch the same file, so they merge without a conflict. Each row is one call of the shared
evaluator (50 episodes, fixed seeds), tagged with the method, the data it used (demos) and the
compute it used (env steps, wall-clock hours).
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def results_dir() -> Path:
    """results/ in the repo, or $PUSHTBENCH_RESULTS (tests and smoke runs use a temp dir)."""
    return Path(os.environ.get("PUSHTBENCH_RESULTS", REPO_ROOT / "results"))


def outputs_dir() -> Path:
    """outputs/ in the repo (checkpoints, logs; git-ignored), or $PUSHTBENCH_OUTPUTS."""
    return Path(os.environ.get("PUSHTBENCH_OUTPUTS", REPO_ROOT / "outputs"))


def evals_dir() -> Path:
    return results_dir() / "evals"


def eval_csv(run_id: str) -> Path:
    """results/evals/<run_id>.csv: every evaluation of one run (docs/plan.md section 2.5)."""
    if not run_id:
        raise ValueError("an eval row needs a run_id: rows are stored one file per run")
    return evals_dir() / f"{run_id}.csv"


def load_evals(**read_csv_kwargs):
    """All eval rows from every run's file, as one DataFrame in timestamp order (empty if none).

    Files written before a column was appended just have NaN in it (columns are append-only).
    """
    old = results_dir() / "evals.csv"
    if old.exists():
        warnings.warn(
            f"{old} uses the old single-file layout and is not read; split its rows into "
            f"{evals_dir()}/<run_id>.csv (SP-7, #26)",
            stacklevel=2,
        )
    import pandas as pd

    paths = sorted(evals_dir().glob("*.csv"))
    if not paths:
        return pd.DataFrame(columns=EVAL_COLUMNS)
    df = pd.concat([pd.read_csv(p, **read_csv_kwargs) for p in paths], ignore_index=True)
    return df.sort_values("timestamp", kind="stable", ignore_index=True)


def rel(path) -> str:
    """Path relative to the repo when it is inside it, with forward slashes on every OS, so CSV rows
    stay portable."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


EVAL_COLUMNS = [
    "timestamp",
    "run_id",
    # method: diffusion | diffusion_keypoints | act | bc | sac | ppo | hybrid_bc_sac | hybrid_bc_ppo |
    #         sac_demo_buffer | ucb | even | ucb_arm | even_arm | pretrained_diffusion | random
    "method",
    "family",  # il | rl | hybrid | bandit | baseline
    "seed",  # training seed (blank for imitation runs trained once)
    "obs",  # pixels_agent_pos | keypoints
    "n_demos",  # demo episodes used for training (0 for pure RL)
    "demo_frac",
    "env_steps",  # environment steps used for training up to this checkpoint
    "train_steps",  # gradient steps (imitation) or learner updates
    "train_hours",  # wall-clock training hours up to this checkpoint
    "device",  # cpu | cuda:<gpu name> | mps
    "n_episodes",
    "success_rate",
    "success_ci_low",
    "success_ci_high",
    "avg_sum_reward",
    "avg_max_reward",
    "avg_ep_len",
    "eval_seed_start",
    "checkpoint",
    "git_commit",
    "notes",
    # provenance (SP-2, #16); "" when it doesn't apply, e.g. no dataset for pure RL
    "config_path",  # config file the run was trained from
    "dataset_repo",  # Hugging Face dataset the demos came from
    "dataset_revision",  # commit SHA of that dataset on the Hub
    "wandb_run_id",
]


def hf_dataset_revision(repo_id: str, revision: str | None = None) -> str:
    """Commit SHA of a Hub dataset at `revision` (default: main), from the local HF cache.

    huggingface_hub keeps each download under `.../snapshots/<commit sha>/`, so the folder name is
    the exact revision the data was read from. Only `meta/` is fetched (small, usually cached).
    """
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, repo_type="dataset", revision=revision, allow_patterns=["meta/*"])).name


def wandb_run_id(run) -> str:
    return getattr(run, "id", "") or ""


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate. Behaves well at 0% and 100%."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "nogit"


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        try:
            import torch

            return f"cuda:{torch.cuda.get_device_name(0)}"
        except Exception:
            return device
    if device == "cpu":
        return f"cpu:{platform.processor() or platform.machine()}"
    return device


def append_eval_row(row: dict, path: Path | None = None) -> None:
    unknown = set(row) - set(EVAL_COLUMNS)
    if unknown:
        raise KeyError(f"unknown eval columns: {sorted(unknown)}")
    path = path or eval_csv(row.get("run_id", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    full = {k: row.get(k, "") for k in EVAL_COLUMNS}
    full["timestamp"] = full["timestamp"] or time.strftime("%Y-%m-%dT%H:%M:%S")
    full["git_commit"] = full["git_commit"] or git_commit()
    if path.exists():
        _upgrade_header(path)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVAL_COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow(full)


def _upgrade_header(path: Path) -> None:
    """A run's file written before columns were appended gets the new header, old rows padded with "".

    Without this, a new row would have more fields than the file's header.
    """
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0] if rows else []
    if header == EVAL_COLUMNS:
        return
    if header != EVAL_COLUMNS[: len(header)]:
        raise ValueError(f"{path}: header is not a prefix of EVAL_COLUMNS; columns are append-only")
    pad = [""] * (len(EVAL_COLUMNS) - len(header))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(EVAL_COLUMNS)
        w.writerows(r + pad for r in rows[1:])


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")  # end-of-file-fixer wants it


class Stopwatch:
    """Counts wall-clock time spent training, pausing while we evaluate.

    Evaluation time is excluded so 'train_hours' means the compute the method needed,
    not the cost of measuring it.
    """

    def __init__(self) -> None:
        self._total = 0.0
        self._start: float | None = None

    def start(self) -> None:
        if self._start is None:
            self._start = time.perf_counter()

    def stop(self) -> None:
        if self._start is not None:
            self._total += time.perf_counter() - self._start
            self._start = None

    @property
    def hours(self) -> float:
        running = time.perf_counter() - self._start if self._start is not None else 0.0
        return (self._total + running) / 3600.0


def run_dir(run_id: str) -> Path:
    d = outputs_dir() / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d
