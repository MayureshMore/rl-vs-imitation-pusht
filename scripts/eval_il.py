"""Score imitation checkpoints with the shared 50-episode evaluation.

    python scripts/eval_il.py diffusion_f0.10_s0           # every saved checkpoint of one run
    python scripts/eval_il.py --all                        # every run in results/il_runs.csv
    python scripts/eval_il.py --all --last-only            # final checkpoints only (saves GPU time)

Training hours come from results/il_runs.csv (summed over resumed sessions). A checkpoint at
step k is charged k/steps of them, since lerobot-train runs at a steady rate. Evaluation time is
never counted as training.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.evaluate import evaluate_and_log, summary_line
from pushtbench.policies import LeRobotPolicy
from pushtbench.results import REPO_ROOT, evals_csv, rel, results_dir


def load_runs() -> dict[str, dict]:
    path = results_dir() / "il_runs.csv"
    if not path.exists():
        sys.exit(f"{path} not found: train with scripts/train_il.sh first")
    runs: dict[str, dict] = {}
    hours = defaultdict(float)
    with path.open() as f:
        for row in csv.DictReader(f):
            runs[row["run_id"]] = row
            hours[row["run_id"]] += float(row["session_hours"])
    for rid in runs:
        runs[rid]["train_hours"] = hours[rid]
    return runs


def already_scored() -> set[tuple[str, str]]:
    path = evals_csv()
    if not path.exists():
        return set()
    with path.open() as f:
        return {(r["run_id"], r["train_steps"]) for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--last-only", action="store_true")
    ap.add_argument("--device", help="cuda | mps | cpu (default: best available)")
    ap.add_argument("--n-episodes", type=int, default=50)
    ap.add_argument("--redo", action="store_true", help="re-score checkpoints already in evals.csv")
    args = ap.parse_args()

    runs = load_runs()
    ids = list(runs) if args.all else args.run_ids
    if not ids:
        ap.error("give run ids or --all")
    done = set() if args.redo else already_scored()
    for rid in ids:
        run = runs[rid]
        ckpt_root = REPO_ROOT / run["output_dir"] / "checkpoints"
        ckpts = sorted(p for p in ckpt_root.glob("[0-9]*") if (p / "pretrained_model").is_dir())
        if args.last_only:
            ckpts = ckpts[-1:]
        if not ckpts:
            print(f"[{rid}] no checkpoints under {ckpt_root}")
            continue
        for ck in ckpts:
            step = int(ck.name)
            if (rid, str(step)) in done:
                print(f"[{rid}] step {step} already scored (use --redo)")
                continue
            hours = run["train_hours"] * step / int(run["steps"])
            meta = {
                "run_id": rid,
                "method": run["policy"],
                "family": "il",
                "seed": run["seed"],
                "n_demos": run["n_demos"],
                "demo_frac": run["demo_frac"],
                "env_steps": 0,
                "train_steps": step,
                "train_hours": round(hours, 4),
                "device": run["device"],
                "checkpoint": rel(ck / "pretrained_model"),
                "notes": run["dataset"],
            }
            policy = LeRobotPolicy(ck / "pretrained_model", device=args.device)
            meta["obs"] = policy.obs
            res = evaluate_and_log(policy, meta, n_episodes=args.n_episodes)
            print(f"[{rid}] step {step:>7,} ({hours:.2f} train-h): {summary_line(res)}", flush=True)


if __name__ == "__main__":
    main()
