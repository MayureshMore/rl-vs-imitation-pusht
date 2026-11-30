"""Check the "hover under 95%" prediction for one RL method: success vs max coverage, per seed.

    python scripts/plot_hover.py                    # sac -> plots/sac_hover.png
    python scripts/plot_hover.py --method sac_env_success

Reads results/evals.csv and the per-episode files in results/eval_details/ (PUSHTBENCH_RESULTS
moves both, PUSHTBENCH_PLOTS moves the output). Three panels, one line or dot column per seed:

  1. success rate vs env steps
  2. average max reward vs env steps; max reward 1.0 means coverage above 95%, i.e. success
  3. every test episode's max reward at each seed's final checkpoint

A method that hovers has panel 2 high, panel 1 near zero and panel 3 bunched just under 1.0.
Also prints, per seed at the final checkpoint, how close the episodes got.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.results import REPO_ROOT, evals_csv, results_dir

PLOTS = Path(os.environ.get("PUSHTBENCH_PLOTS", REPO_ROOT / "plots"))
# One color and one marker per seed, so seeds stay apart without color.
SEED_STYLE = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"), ("#eda100", "D"), ("#e87ba4", "v")]
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#dddcd6"


def load(method: str) -> pd.DataFrame:
    df = pd.read_csv(evals_csv())
    df = df[df["method"] == method].dropna(subset=["env_steps"])
    if df.empty:
        sys.exit(f"no rows for method {method!r} in {evals_csv()}")
    # a rerun of the same checkpoint appends a row; keep the newest
    return df.drop_duplicates(["run_id", "env_steps"], keep="last").sort_values(["seed", "env_steps"])


def final_episodes(run: pd.DataFrame) -> tuple[int, list[dict]]:
    step = int(run["env_steps"].max())
    run_id = run["run_id"].iloc[0]
    detail = json.loads((results_dir() / "eval_details" / f"{run_id}__{step}.json").read_text())
    return step, detail["per_episode"]


def style_axes(ax) -> None:
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def plot(df: pd.DataFrame, method: str, out: Path) -> None:
    runs = [g for _, g in df.groupby("seed")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    ax_s, ax_r, ax_e = axes

    # direct labels at the end of each reward line, pushed apart where lines end close together
    ends = sorted((run["avg_max_reward"].iloc[-1], int(run["seed"].iloc[0])) for run in runs)
    label_y, last = {}, -np.inf
    for y, seed in ends:
        label_y[seed] = last = max(y, last + 0.06)

    for i, run in enumerate(runs):
        color, marker = SEED_STYLE[i % len(SEED_STYLE)]
        seed = int(run["seed"].iloc[0])
        x = run["env_steps"].to_numpy() / 1e6
        kw = dict(color=color, marker=marker, ms=4, lw=2, label=f"seed {seed}")
        ax_s.plot(x, run["success_rate"].to_numpy() * 100, **kw)
        ax_r.plot(x, run["avg_max_reward"].to_numpy(), **kw)
        ax_r.annotate(
            f"seed {seed}",
            (x[-1], run["avg_max_reward"].iloc[-1]),
            xytext=(x[-1] + 0.03, label_y[seed]),
            textcoords="data",
            va="center",
            fontsize=8,
            color=INK,
        )

        step, eps = final_episodes(run)
        mx = np.array([e["max_reward"] for e in eps])
        jitter = np.random.default_rng(seed).uniform(-0.18, 0.18, len(mx))
        ax_e.scatter(i + jitter, mx, s=22, color=color, marker=marker, edgecolors="white", linewidths=0.6)
        succ = sum(e["success"] for e in eps)
        # mean reward per step as a share of the episode's max: near 1 = it gets there early and stays
        held = np.mean([e["sum_reward"] / e["length"] / e["max_reward"] for e in eps if e["max_reward"] > 0])
        print(
            f"{run['run_id'].iloc[0]} at {step:,} steps: success {succ}/{len(eps)}, "
            f"max reward median {np.median(mx):.2f}, >= 0.9 in {(mx >= 0.9).sum()}/{len(eps)}, "
            f">= 0.8 in {(mx >= 0.8).sum()}/{len(eps)}, mean reward per step / max {held:.2f}"
        )

    for ax in axes:
        style_axes(ax)
    for ax in (ax_r, ax_e):
        ax.axhline(1.0, color=INK, lw=1, ls="--")
        ax.set_ylim(0, 1.08)
    ax_r.text(0.01, 1.02, "success: coverage > 95%", transform=ax_r.get_yaxis_transform(), fontsize=8, color=INK)

    ax_s.set_ylim(-3, 103)
    ax_s.set_ylabel("success rate, % (50 episodes)", color=INK, fontsize=9)
    ax_s.set_title("Success", color=INK, fontsize=10, loc="left")
    ax_r.set_ylabel("avg max reward (max coverage / 0.95)", color=INK, fontsize=9)
    ax_r.set_title("How close the episodes get", color=INK, fontsize=10, loc="left")
    for ax in (ax_s, ax_r):
        ax.set_xlabel("environment steps (millions)", color=INK, fontsize=9)
    ax_r.set_xlim(right=ax_r.get_xlim()[1] * 1.12)  # room for the direct labels
    ax_s.legend(fontsize=8, frameon=False, loc="upper left", labelcolor=INK)

    ax_e.set_xticks(range(len(runs)), [f"seed {int(r['seed'].iloc[0])}" for r in runs])
    ax_e.set_xlim(-0.6, len(runs) - 0.4)
    ax_e.set_ylabel("max reward in the episode", color=INK, fontsize=9)
    ax_e.set_title("Each test episode, final checkpoint", color=INK, fontsize=10, loc="left")

    fig.suptitle(
        f"{method} on Push-T: does it hover just under the success bar?", color=INK, fontsize=11, x=0.01, ha="left"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="sac")
    ap.add_argument("--out", type=Path, default=None, help="default: plots/<method>_hover.png")
    args = ap.parse_args()
    plot(load(args.method), args.method, args.out or PLOTS / f"{args.method}_hover.png")


if __name__ == "__main__":
    main()
