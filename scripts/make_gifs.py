"""Rollout GIFs for the README: one success and one failure per method.

    python scripts/make_gifs.py                 # every method in results/evals.csv
    python scripts/make_gifs.py sac diffusion   # just these

Uses each method's final checkpoint (seed 0, or the first run found; for imitation the run with
the most demos), runs the test seeds in order and keeps the first success and the first failure.
Writes media/gifs/<method>_{success,failure}.gif and media/gifs/index.json, and prints a
Markdown table for the README with an empty "why it failed" column to fill in by watching them.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.evaluate import GIF_DIR, run_episodes
from pushtbench.policies import load_policy
from pushtbench.results import REPO_ROOT, evals_csv

SKIP = {"random", "ucb_arm", "even_arm"}


def pick_checkpoints(df: pd.DataFrame) -> dict[str, pd.Series]:
    df = df.copy()
    for c in ("seed", "n_demos", "env_steps", "train_steps"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = {}
    for method, g in df.groupby("method"):
        if method in SKIP:
            continue
        g = g.sort_values(["n_demos", "env_steps", "train_steps"], na_position="first")
        seed0 = g[g["seed"].fillna(0) == 0]
        g = seed0 if not seed0.empty else g
        out[method] = g.iloc[-1]
    return out


def policy_kind(row: pd.Series) -> tuple[str, str | None]:
    ck = str(row["checkpoint"])
    if row["method"] == "bc":
        return "bc", None
    if ck.endswith(".zip"):
        return "sb3", "ppo" if "ppo" in row["method"] else "sac"
    return "lerobot", None


def main() -> None:
    df = pd.read_csv(evals_csv(), dtype=str)
    rows = pick_checkpoints(df)
    wanted = sys.argv[1:] or list(rows)
    index_path = GIF_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for m in wanted:
        if m not in rows:
            print(f"skip {m}: not in evals.csv")
            continue
        row = rows[m]
        kind, algo = policy_kind(row)
        path = row["checkpoint"]
        if not Path(path).is_absolute() and (REPO_ROOT / path).exists():
            path = str(REPO_ROOT / path)
        policy = load_policy(kind, path=path, algo=algo)
        res = run_episodes(policy, n_episodes=50, gif_prefix=m, stop_after_gifs=True)
        index[m] = {"checkpoint": row["checkpoint"], **res["gifs"]}
        got = ", ".join(f"{k} (seed {v['seed']})" for k, v in res["gifs"].items())
        print(f"{m}: {got or 'no episodes?'}")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=1))

    print("\n| Method | Success | Failure | Why it failed |\n|---|---|---|---|")
    for m, v in index.items():
        cells = [
            f"![{m} {k}](media/gifs/{m}_{k}.gif)" if k in v else "(none in 50 episodes)" for k in ("success", "failure")
        ]
        print(f"| {m} | {cells[0]} | {cells[1]} | |")


if __name__ == "__main__":
    main()
