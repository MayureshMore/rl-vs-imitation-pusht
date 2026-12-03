"""Make the README plots and summary tables from results/evals/*.csv and results/ucb_log.csv.

    python scripts/plot_results.py [--target 0.5]

Writes:
  plots/il_success_vs_demos.png     imitation: success vs number of demos
  plots/rl_success_vs_steps.png     RL and hybrids: success vs env steps, mean and spread over seeds
  plots/ucb_vs_even.png             bandit: validation score vs budget, and where UCB spent it
  results/SUMMARY.md                best/final success, data needed, compute and cost, per method

Cost = train hours x the hourly rate for the run's hardware class in configs/cost_rates.yaml
(TODO(rate) until the team has agreed a rate; see docs/decisions.md).

Numbers in the table come from each run's final checkpoint (picking the best checkpoint on the
test seeds would be optimistic). "Best" is shown next to it for reference only.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.results import REPO_ROOT, evals_dir, load_evals, results_dir, wilson_interval

PLOTS = Path(os.environ.get("PUSHTBENCH_PLOTS", REPO_ROOT / "plots"))
COST_RATES = REPO_ROOT / "configs" / "cost_rates.yaml"


def load_rates(path: Path = COST_RATES) -> dict:
    return yaml.safe_load(path.read_text())


def hardware_class(device) -> str:
    """`cpu:Apple M3 Max` -> `cpu`, `cuda:Tesla T4` -> `cuda`, `mps` -> `mps`."""
    return "" if pd.isna(device) else str(device).split(":", 1)[0]


def fmt_cost(hours: float, device, rates: dict) -> str:
    if pd.isna(hours):
        return "–"
    rate = rates["per_hour"].get(hardware_class(device))
    return "TODO(rate)" if rate is None else f"{hours * rate:.2f} {rates['currency']}"


def fmt_cost_per_run(g: pd.DataFrame, rates: dict) -> str:
    """Mean cost of a method's runs, each priced by its own hardware (seeds may run on different machines)."""
    runs = g.dropna(subset=["train_hours"])
    if runs.empty:
        return "–"
    per_run = [rates["per_hour"].get(hardware_class(d)) for d in runs["device"]]
    if any(r is None for r in per_run):
        return "TODO(rate)"
    costs = [h * r for h, r in zip(runs["train_hours"], per_run, strict=True)]
    return f"{sum(costs) / len(costs):.2f} {rates['currency']}"


def compute_table(fin: pd.DataFrame, rates: dict) -> str:
    """Train hours and cost per hardware class, summed over every run's final checkpoint."""
    lines = [
        "| Hardware | Runs | Train hours (all runs) | Rate / hour | Cost (all runs) |",
        "|---|---|---|---|---|",
    ]
    for hw, g in fin.assign(_hw=fin["device"].map(hardware_class)).groupby("_hw", sort=True):
        hours = g["train_hours"].sum()
        rate = rates["per_hour"].get(hw)
        rate_s = "TODO(rate)" if rate is None else f"{rate:.2f} {rates['currency']}"
        lines.append(
            f"| {hw or '–'} | {len(g)} | {hours:.2f} | {rate_s} | {fmt_cost(hours, g['device'].iloc[0], rates)} |"
        )
    return "\n".join(lines)


NUM = [
    "seed",
    "n_demos",
    "demo_frac",
    "env_steps",
    "train_steps",
    "train_hours",
    "n_episodes",
    "success_rate",
    "success_ci_low",
    "success_ci_high",
    "avg_sum_reward",
    "avg_max_reward",
    "avg_ep_len",
]
IL_ORDER = ["diffusion", "act", "diffusion_keypoints", "bc"]
COLORS = {
    "diffusion": "#2a6fdb",
    "act": "#e07a1f",
    "diffusion_keypoints": "#7b4fc9",
    "bc": "#7a7a7a",
    "sac": "#d1495b",
    "ppo": "#00798c",
    "hybrid_bc_sac": "#edae49",
    "hybrid_bc_ppo": "#66a182",
    "sac_demo_buffer": "#8d6a9f",
    "hybrid_bc_sac_demo_buffer": "#3d405b",
    "ucb": "#d1495b",
    "even": "#7a7a7a",
}


def load() -> pd.DataFrame:
    df = load_evals()
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["successes"] = (df["success_rate"] * df["n_episodes"]).round()
    return df


def final_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Last checkpoint of every run (by env steps, then training steps)."""
    key = df["env_steps"].fillna(0) * 1e6 + df["train_steps"].fillna(0)
    return df.assign(_k=key).sort_values("_k").groupby("run_id").tail(1).drop(columns="_k")


def pooled_ci(group: pd.DataFrame) -> tuple[float, float, float]:
    s, n = int(group["successes"].sum()), int(group["n_episodes"].sum())
    lo, hi = wilson_interval(s, n)
    return s / n, lo, hi


def plot_il(df: pd.DataFrame) -> bool:
    il = final_rows(df[df["family"] == "il"])
    pre = df[df["method"] == "pretrained_diffusion"]
    if il.empty and pre.empty:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in [m for m in IL_ORDER if m in set(il["method"])] + sorted(set(il["method"]) - set(IL_ORDER)):
        g = il[il["method"] == m].groupby("n_demos")
        xs, ys, los, his = [], [], [], []
        for n, grp in g:
            p, lo, hi = pooled_ci(grp)
            xs.append(n)
            ys.append(p * 100)
            los.append((p - lo) * 100)
            his.append((hi - p) * 100)
        seeds = il[il["method"] == m]["seed"].nunique()
        ax.errorbar(
            xs,
            ys,
            yerr=[los, his],
            marker="o",
            capsize=3,
            color=COLORS.get(m),
            label=f"{m} ({seeds} seed{'s' if seeds > 1 else ''})",
        )
    if not pre.empty:
        p, lo, hi = pooled_ci(pre.tail(1))
        ax.errorbar(
            [206],
            [p * 100],
            yerr=[[(p - lo) * 100], [(hi - p) * 100]],
            marker="*",
            ms=12,
            capsize=3,
            color="black",
            ls="none",
            label="pretrained Diffusion (LeRobot, 175k steps)",
        )
    ax.set_xlabel("demo episodes used for training (of 206)")
    ax.set_ylabel("success rate, % (50 episodes, 95% CI)")
    ax.set_xticks([21, 52, 103, 206])
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Imitation learning on Push-T: success vs demos")
    fig.tight_layout()
    fig.savefig(PLOTS / "il_success_vs_demos.png", dpi=160)
    plt.close(fig)
    return True


def curves(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """success per (run, env_steps) -> mean / min / max across seeds at each eval point."""
    d = df[df["method"] == method].dropna(subset=["env_steps"])
    piv = d.pivot_table(index="env_steps", columns="run_id", values="success_rate", aggfunc="last")
    out = pd.DataFrame(
        {
            "mean": piv.mean(axis=1),
            "min": piv.min(axis=1),
            "max": piv.max(axis=1),
            "std": piv.std(axis=1, ddof=0),
            "n": piv.notna().sum(axis=1),
        }
    )
    return out[out["n"] == out["n"].max()] if len(out) else out


def plot_rl(df: pd.DataFrame) -> bool:
    rl = df[df["family"].isin(["rl", "hybrid"])]
    if rl.empty:
        return False
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for m in sorted(set(rl["method"])):
        c = curves(rl, m)
        if c.empty:
            continue
        x = c.index.values / 1e6
        n = int(c["n"].max())
        ax.plot(x, c["mean"] * 100, color=COLORS.get(m), label=f"{m} (mean of {n} seed{'s' if n > 1 else ''})")
        if n > 1:
            ax.fill_between(x, c["min"] * 100, c["max"] * 100, color=COLORS.get(m), alpha=0.15)
    il = final_rows(df[(df["family"] == "il") & (df["n_demos"] == 206)])
    for m, grp in il.groupby("method"):
        ax.axhline(
            grp["success_rate"].mean() * 100, ls="--", lw=1, color=COLORS.get(m), label=f"{m}, 206 demos (no env steps)"
        )
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("success rate, % (50 episodes)")
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("RL and hybrids on Push-T: success vs env steps (band = min-max over seeds)")
    fig.tight_layout()
    fig.savefig(PLOTS / "rl_success_vs_steps.png", dpi=160)
    plt.close(fig)
    return True


def plot_ucb() -> dict | None:
    path = results_dir() / "ucb_log.csv"
    if not path.exists():
        return None
    log = pd.read_csv(path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    budget_share = {}
    for mode, g_mode in log.groupby("mode"):
        best_curves = []
        for _seed, g in g_mode.groupby("seed"):
            last, rows = {}, []
            for _, r in g.sort_values("pull").iterrows():
                last[r["arm"]] = r["score"]
                rows.append((r["total_steps"], max(last.values())))
            best_curves.append(pd.Series(dict(rows)))
        cur = pd.concat(best_curves, axis=1)
        ax1.plot(cur.index / 1e6, cur.mean(axis=1), color=COLORS.get(mode), label=f"{mode} ({cur.shape[1]} seeds)")
        if cur.shape[1] > 1:
            ax1.fill_between(cur.index / 1e6, cur.min(axis=1), cur.max(axis=1), color=COLORS.get(mode), alpha=0.15)
        budget_share[mode] = cur.mean(axis=1)
    if {"ucb", "even"} <= set(budget_share):
        target = budget_share["even"].iloc[-1]
        reached = budget_share["ucb"][budget_share["ucb"] >= target]
        if len(reached):
            frac = reached.index[0] / budget_share["ucb"].index[-1]
            ax1.axhline(target, ls=":", color="gray")
            ax1.set_title(f"UCB matched the even split's final score at {frac:.0%} of the budget", fontsize=9)
            budget_share["ucb_budget_frac_to_match_even"] = frac
    ax1.set_xlabel("total env steps across arms (millions)")
    ax1.set_ylabel("best arm's validation score")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ucb = log[log["mode"] == "ucb"]
    if not ucb.empty:
        pulls = ucb.groupby(["seed", "arm"]).size().unstack(fill_value=0)
        pulls.T.plot.bar(ax=ax2, rot=0)
        ax2.set_ylabel("pulls (chunks of env steps)")
        ax2.set_title("Where UCB spent the budget, per seed", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "ucb_vs_even.png", dpi=160)
    plt.close(fig)
    return {k: v for k, v in budget_share.items() if not isinstance(v, pd.Series)}


def steps_to_target(df: pd.DataFrame, method: str, target: float):
    c = curves(df, method)
    hit = c[c["mean"] >= target]
    return None if hit.empty else float(hit.index[0])


def fmt_pct(mean, std=None):
    if pd.isna(mean):
        return "–"
    return f"{mean * 100:.0f}%" + (f" ± {std * 100:.0f}" if std is not None and not pd.isna(std) and std > 0 else "")


def summary_table(df: pd.DataFrame, target: float, rates: dict) -> str:
    fin = final_rows(df[~df["method"].isin(["ucb_arm", "even_arm"])])
    best = df.groupby("run_id")["success_rate"].max()
    lines = [
        f"| Method | Family | Obs | Runs | Demos | Final success (mean ± sd over runs) | Best checkpoint | "
        f"Env steps | Env steps to {target:.0%} | Train hours / run | Train hours (all runs) | Hardware | "
        f"Cost / run |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (m, nd), g in fin.groupby(["method", "n_demos"], dropna=False, sort=False):
        fam = g["family"].iloc[0]
        b = best[g["run_id"]].mean()
        sd = g["success_rate"].std(ddof=0) if len(g) > 1 else None
        steps = g["env_steps"].max()
        to_t = steps_to_target(df, m, target) if fam in ("rl", "hybrid") else None
        lines.append(
            "| "
            + " | ".join(
                [
                    m,
                    str(fam),
                    str(g["obs"].iloc[0]),
                    str(len(g)),
                    "–" if pd.isna(nd) or nd == 0 else f"{int(nd)}",
                    fmt_pct(g["success_rate"].mean(), sd),
                    fmt_pct(b),
                    "–" if pd.isna(steps) or steps == 0 else f"{steps / 1e6:.2f} M",
                    "–" if fam not in ("rl", "hybrid") else ("not reached" if to_t is None else f"{to_t / 1e6:.2f} M"),
                    "–" if pd.isna(g["train_hours"].mean()) else f"{g['train_hours'].mean():.2f}",
                    "–" if pd.isna(g["train_hours"].mean()) else f"{g['train_hours'].sum():.2f}",
                    str(g["device"].iloc[0]),
                    fmt_cost_per_run(g, rates),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.5, help="success level for 'env steps to reach'")
    args = ap.parse_args()
    PLOTS.mkdir(exist_ok=True)
    if not any(evals_dir().glob("*.csv")):
        sys.exit(f"no results in {evals_dir()}: run some evaluations first")
    df = load()
    made = [
        name for name, ok in [("il_success_vs_demos.png", plot_il(df)), ("rl_success_vs_steps.png", plot_rl(df))] if ok
    ]
    bandit = plot_ucb()
    if bandit is not None:
        made.append("ucb_vs_even.png")
    rates = load_rates()
    table = summary_table(df, args.target, rates)
    out = [
        "# Results summary",
        "",
        "Generated by `scripts/plot_results.py` from `results/evals/`. "
        "Each run is scored at its final checkpoint with the shared 50-episode evaluation (seeds 1000-1049).",
        "",
        table,
        "",
        "## Compute",
        "",
        "Wall-clock training hours (evaluation excluded) of every run's final checkpoint, by hardware. "
        "Cost uses the hourly rates in `configs/cost_rates.yaml`; their source is in `docs/decisions.md`.",
        "",
        compute_table(final_rows(df[~df["method"].isin(["ucb_arm", "even_arm"])]), rates),
        "",
    ]
    bandit_rows = df[df["method"].isin(["ucb", "even"])]
    if not bandit_rows.empty:
        out += [
            "## Bandit allocation",
            "",
            "| Mode | Seeds | Selected arms | Test success (mean ± sd) | Budget (env steps) | Train hours / run |",
            "|---|---|---|---|---|---|",
        ]
        for mode, g in bandit_rows.groupby("method"):
            sd = g["success_rate"].std(ddof=0) if len(g) > 1 else None
            out.append(
                f"| {mode} | {len(g)} | {', '.join(g['notes'].str.replace('selected=', ''))} | "
                f"{fmt_pct(g['success_rate'].mean(), sd)} | {g['env_steps'].max() / 1e6:.2f} M | "
                f"{g['train_hours'].mean():.2f} |"
            )
        if bandit and "ucb_budget_frac_to_match_even" in bandit:
            out += [
                "",
                f"UCB matched the even split's final validation score after "
                f"{bandit['ucb_budget_frac_to_match_even']:.0%} of the budget.",
            ]
    (results_dir() / "SUMMARY.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nplots: {', '.join(made) or 'none'}  ->  {PLOTS}")
    if bandit:
        print(json.dumps(bandit))


if __name__ == "__main__":
    main()
