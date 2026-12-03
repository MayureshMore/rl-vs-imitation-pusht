"""Does an RL method stop exploring before it finds reward? Policy spread and test coverage, per seed.

    python scripts/plot_exploration.py                              # ppo, ppo_reach_goal
    python scripts/plot_exploration.py --methods ppo --out plots/ppo_only.png
    python scripts/plot_exploration.py --methods sac sac_demo_buffer hybrid_bc_sac --tag train/ent_coef --logy

Two panels, one line per seed, one color per method:

  1. a TensorBoard scalar from training: by default the policy's action standard deviation
     (`train/std`, logged by SB3 for PPO, in [-1, 1] action units); for SAC, `train/ent_coef`, the
     entropy weight that tunes its exploration
  2. average max reward on the 50 test episodes vs env steps (1.0 = success)

Reads the TensorBoard logs in outputs/<run_id>/tb/ (PUSHTBENCH_OUTPUTS moves them) and
results/evals.csv (PUSHTBENCH_RESULTS moves it); PUSHTBENCH_PLOTS moves the output.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.results import REPO_ROOT, evals_csv, outputs_dir

PLOTS = Path(os.environ.get("PUSHTBENCH_PLOTS", REPO_ROOT / "plots"))
METHOD_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#dddcd6"


def tb_scalar(run_id: str, tag: str) -> pd.DataFrame:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = []
    for f in sorted((outputs_dir() / run_id / "tb").rglob("events.out.tfevents.*")):
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags()["scalars"]:
            rows += [(e.step, e.value) for e in acc.Scalars(tag)]
    return pd.DataFrame(rows, columns=["step", "value"]).drop_duplicates("step", keep="last").sort_values("step")


def style(ax) -> None:
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.set_xlabel("environment steps (millions)", color=INK, fontsize=9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["ppo", "ppo_reach_goal"])
    ap.add_argument("--tag", default="train/std")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--logy", action="store_true", help="log scale for the training scalar")
    ap.add_argument("--title", default="Does exploration stop before the reward is found? (one line per seed)")
    args = ap.parse_args()

    evals = pd.read_csv(evals_csv()).dropna(subset=["env_steps"])
    evals = evals.drop_duplicates(["run_id", "env_steps"], keep="last")
    fig, (ax_s, ax_r) = plt.subplots(1, 2, figsize=(10, 3.9))
    for color, method in zip(METHOD_COLORS, args.methods, strict=False):
        runs = evals[evals["method"] == method]
        if runs.empty:
            sys.exit(f"no rows for method {method!r} in {evals_csv()}")
        for i, (run_id, run) in enumerate(sorted(runs.groupby("run_id"))):
            label = method if i == 0 else None
            spread = tb_scalar(run_id, args.tag)
            if not spread.empty:
                ax_s.plot(spread["step"] / 1e6, spread["value"], color=color, lw=1.5, alpha=0.85, label=label)
            run = run.sort_values("env_steps")
            ax_r.plot(run["env_steps"] / 1e6, run["avg_max_reward"], color=color, lw=1.5, alpha=0.85, label=label)
            print(
                f"{run_id}: {args.tag} {spread['value'].iloc[0]:.3f} -> {spread['value'].iloc[-1]:.3f}; "
                f"avg max reward {run['avg_max_reward'].iloc[0]:.3f} -> {run['avg_max_reward'].iloc[-1]:.3f}"
                if not spread.empty
                else f"{run_id}: no {args.tag} in its TensorBoard log"
            )
    for ax in (ax_s, ax_r):
        style(ax)
    if args.logy:
        ax_s.set_yscale("log")
    else:
        ax_s.set_ylim(bottom=0)
    is_std = args.tag == "train/std"
    ax_s.set_ylabel(f"{args.tag}" + (" (action units, [-1, 1])" if is_std else ""), color=INK, fontsize=9)
    ax_s.set_title(
        "Exploration: " + ("the policy's action spread" if is_std else f"`{args.tag}` in training"),
        color=INK,
        fontsize=10,
        loc="left",
    )
    ax_r.set_ylabel("avg max reward, 50 test episodes", color=INK, fontsize=9)
    ax_r.set_title("Test coverage (1.0 = success)", color=INK, fontsize=10, loc="left")
    ax_r.set_ylim(0, 1.08)
    ax_r.axhline(1.0, color=INK, lw=1, ls="--")
    ax_s.legend(fontsize=8, frameon=False, labelcolor=INK)
    fig.suptitle(
        args.title,
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    out = args.out or PLOTS / f"{'_'.join(args.methods)}_exploration.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
