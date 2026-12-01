"""Compare an RL reward-shaping variant with its base method, seed by seed.

    python scripts/compare_shaping.py                                # sac vs sac_env_success
    python scripts/compare_shaping.py --base sac --variant sac_reach

Reads results/evals.csv and results/eval_details/ (PUSHTBENCH_RESULTS moves both) and the
TensorBoard logs in outputs/<run_id>/tb/ (PUSHTBENCH_OUTPUTS moves them). Prints a Markdown table
with one row per seed:

  - success k/n (95% Wilson CI) and average max reward at the final checkpoint, for both methods
  - the first training step where SB3 logged a training success, for both methods. SB3's
    rollout/success_rate is the share of successes in the last 100 training episodes, logged
    every few episodes, so this is the first logged step after the first success.
  - the first evaluation checkpoint where the variant's per-episode results differ from the base
    run's by more than float rounding

A success bonus changes the reward only on a success. With the same seed, a variant that only adds
one should match the base run until the first training success; the last two columns check that.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.results import evals_csv, outputs_dir, results_dir

# Same-seed runs that should match still differ by about 1e-15 (float rounding), so compare with
# a tolerance: max reward per episode, and sum reward per step.
TOL = 1e-6


def load(method: str) -> dict[int, pd.DataFrame]:
    df = pd.read_csv(evals_csv())
    df = df[df["method"] == method].dropna(subset=["env_steps"])
    if df.empty:
        sys.exit(f"no rows for method {method!r} in {evals_csv()}")
    df = df.drop_duplicates(["run_id", "env_steps"], keep="last")
    return {int(seed): run.sort_values("env_steps") for seed, run in df.groupby("seed")}


def episodes(run_id: str, step: int) -> list[dict]:
    return json.loads((results_dir() / "eval_details" / f"{run_id}__{step}.json").read_text())["per_episode"]


def same_episodes(a: list[dict], b: list[dict]) -> bool:
    return len(a) == len(b) and all(
        x["seed"] == y["seed"]
        and x["success"] == y["success"]
        and x["length"] == y["length"]
        and abs(x["max_reward"] - y["max_reward"]) <= TOL
        and abs(x["sum_reward"] - y["sum_reward"]) <= TOL * max(x["length"], 1)
        for x, y in zip(a, b, strict=False)
    )


def first_difference(base: pd.DataFrame, variant: pd.DataFrame) -> str:
    base_id, var_id = base["run_id"].iloc[0], variant["run_id"].iloc[0]
    shared = sorted(set(base["env_steps"].astype(int)) & set(variant["env_steps"].astype(int)))
    for step in shared:
        if not same_episodes(episodes(base_id, step), episodes(var_id, step)):
            return f"{step:,}"
    return f"none of {len(shared)}"


def first_train_success(run_id: str) -> str:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = sorted((outputs_dir() / run_id / "tb").rglob("events.out.tfevents.*"))
    if not files:
        return "no log"
    steps = []
    for f in files:
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        if "rollout/success_rate" in acc.Tags()["scalars"]:
            steps += [e.step for e in acc.Scalars("rollout/success_rate") if e.value > 0]
    return f"{min(steps):,}" if steps else "never"


def final(run: pd.DataFrame) -> pd.Series:
    return run.loc[run["env_steps"].idxmax()]


def success(row: pd.Series) -> str:
    n = int(row["n_episodes"])
    k = round(row["success_rate"] * n)
    return f"{k}/{n} ({row['success_ci_low']:.0%}-{row['success_ci_high']:.0%})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="sac")
    ap.add_argument("--variant", default="sac_env_success")
    args = ap.parse_args()
    base, variant = load(args.base), load(args.variant)
    seeds = sorted(set(base) & set(variant))
    if not seeds:
        sys.exit(f"no seed has runs of both {args.base!r} and {args.variant!r}")

    b, v = args.base, args.variant
    print(
        f"| seed | {b} success | {v} success | {b} avg max reward | {v} avg max reward "
        f"| first training success, {b} / {v} | first checkpoint that differs |"
    )
    print("|---|---|---|---|---|---|---|")
    fb, fv = [], []
    for seed in seeds:
        rb, rv = final(base[seed]), final(variant[seed])
        fb.append(rb)
        fv.append(rv)
        steps = (
            f" (at {int(rb['env_steps']):,} / {int(rv['env_steps']):,})" if rb["env_steps"] != rv["env_steps"] else ""
        )
        print(
            f"| {seed} | {success(rb)} | {success(rv)}{steps} "
            f"| {rb['avg_max_reward']:.2f} | {rv['avg_max_reward']:.2f} "
            f"| {first_train_success(rb['run_id'])} / {first_train_success(rv['run_id'])} "
            f"| {first_difference(base[seed], variant[seed])} |"
        )
    fb, fv = pd.DataFrame(fb), pd.DataFrame(fv)
    print(
        f"| mean of {len(seeds)} | {fb['success_rate'].mean():.1%} | {fv['success_rate'].mean():.1%} "
        f"| {fb['avg_max_reward'].mean():.2f} | {fv['avg_max_reward'].mean():.2f} | | |"
    )


if __name__ == "__main__":
    main()
