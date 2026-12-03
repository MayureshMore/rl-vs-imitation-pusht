"""Why does the policy beat its demos? (SP-12, #24). Demos vs a policy's evaluation rollouts.

    python scripts/demos_vs_rollouts.py results/eval_details/<run_id>__<step>.json [...]

Writes results/demos_vs_rollouts.json and prints a table. For the 206 keypoint demos and for each
rollout file it reports episode length, max reward (max coverage / 0.95, capped at 1, the env's
reward) and success, and the success rate if every episode had been cut at the demos' median and
longest length. The env ends an episode at its first success, so a successful rollout's length is
the number of steps it needed. If the policy beats the demos only because it keeps going after a
human would have stopped, its success cut at the demo lengths falls back towards the demos'.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.results import rel, results_dir, write_json


def demo_episodes() -> list[dict]:
    """Per demo: length (= actions taken), max reward, success and the step it first succeeded at.

    Each demo is replayed from its first frame, as scripts/check_demos.py does (the replay matches
    the recorded keypoints within 1 px), and the env's own coverage is read after every action,
    including the last one, whose result the dataset doesn't store.
    """
    from pushtbench.demos import KEYPOINTS_REPO, load_frames
    from pushtbench.envs import make_raw_env, reset_to_keypoints

    df = load_frames(KEYPOINTS_REPO)
    env = make_raw_env("keypoints")
    out = []
    for ep, d in df.groupby("episode_index"):
        es = np.stack(d["observation.environment_state"].to_numpy()).astype(np.float64)
        st = np.stack(d["observation.state"].to_numpy()).astype(np.float64)
        ac = np.stack(d["action"].to_numpy()).astype(np.float64)
        reset_to_keypoints(env, es[0], st[0])
        cov = [float(env.step(a)[4]["coverage"]) for a in ac]
        out.append({"episode": int(ep), **episode_stats(cov)})
    env.close()
    return out


def episode_stats(cov_after_each_action, threshold: float = 0.95) -> dict:
    cov = np.asarray(cov_after_each_action, dtype=float)
    hits = np.flatnonzero(cov > threshold)
    return {
        "length": len(cov),
        "max_reward": float(min(cov.max() / threshold, 1.0)),
        "success": bool(hits.size),
        "success_step": int(hits[0]) + 1 if hits.size else None,
    }


def summarize(episodes: list[dict], cutoffs: dict[str, int]) -> dict:
    """Length, max reward and success of a set of episodes, and success if cut at each cutoff."""
    n = len(episodes)
    lengths = np.array([e["length"] for e in episodes])
    steps = [e["success_step"] for e in episodes if e["success"]]
    failed_max = [e["max_reward"] for e in episodes if not e["success"]]
    return {
        "n": n,
        "success_rate": len(steps) / n,
        "length_median": float(np.median(lengths)),
        "length_max": int(lengths.max()),
        "max_reward_median": float(np.median([e["max_reward"] for e in episodes])),
        "max_reward_median_of_failures": float(np.median(failed_max)) if failed_max else None,
        "success_step_median": float(np.median(steps)) if steps else None,
        "success_rate_if_cut_at": {k: sum(s <= c for s in steps) / n for k, c in cutoffs.items()},
    }


def rollout_episodes(details_path: Path) -> tuple[dict, list[dict]]:
    """Episodes from results/eval_details/*.json; a success's length is its success step."""
    d = json.loads(Path(details_path).read_text())
    eps = [{**e, "success_step": e["length"] if e["success"] else None} for e in d["per_episode"]]
    return d.get("meta", {}), eps


def main(paths: list[str]) -> None:
    demos = demo_episodes()
    lengths = [e["length"] for e in demos]
    cutoffs = {"demo_median_length": int(np.median(lengths)), "demo_max_length": int(max(lengths))}
    out = {"cutoffs": cutoffs, "demos": summarize(demos, cutoffs), "rollouts": {}}
    for p in paths:
        meta, eps = rollout_episodes(Path(p))
        out["rollouts"][meta.get("run_id") or Path(p).stem] = {"details": rel(p), **summarize(eps, cutoffs)}
    write_json(out, results_dir() / "demos_vs_rollouts.json")

    med, mx = cutoffs["demo_median_length"], cutoffs["demo_max_length"]
    cut_med, cut_max = f"cut@{med}", f"cut@{mx}"
    print(f"{'':32} {'n':>4} {'success':>8} {cut_med:>8} {cut_max:>8} {'len med':>8} {'succ step':>9}")
    for name, s in [("demos", out["demos"]), *out["rollouts"].items()]:
        cut = s["success_rate_if_cut_at"]
        step = s["success_step_median"]
        print(
            f"{name:32} {s['n']:>4} {s['success_rate']:>8.1%} {cut['demo_median_length']:>8.1%} "
            f"{cut['demo_max_length']:>8.1%} {s['length_median']:>8.0f} {'-' if step is None else f'{step:.0f}':>9}"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
