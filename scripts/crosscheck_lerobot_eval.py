"""SP-4 (#18): cross-check the shared evaluation against LeRobot's own `lerobot-eval`.

    python scripts/crosscheck_lerobot_eval.py start-states        # CPU, a few seconds
    python scripts/crosscheck_lerobot_eval.py compare OURS.json LEROBOT_EVAL_INFO.json [--seed 1000]

`start-states` checks that our test episodes are the ones `lerobot-eval --seed=1000` plays: episode
k reset with seed 1000 + k gives the same T and agent position in both (LeRobot seeds batch b, env i
with 1000 + b * batch_size + i, so that holds for any batch size).

`compare` joins two runs of the same policy by seed: ours (`results/eval_details/<run_id>__<step>.json`)
and LeRobot's (`<output_dir>/eval_info.json`), and writes `results/crosscheck_lerobot_eval.json`.
lerobot-eval 0.4.4's eval_info.json is `{"per_task": [{"metrics": {"successes", "max_rewards",
"sum_rewards", "video_paths"}}], "per_group", "overall"}`: per-episode lists in episode order, with no
seeds. Episode i was reset with `--seed + i` (batch b, env i gets seed + b * batch_size + i), so
`compare` rebuilds the seeds from the same start seed.

Same start states are not the same episodes for a stochastic policy. We reseed torch per episode;
lerobot-eval seeds it once and samples a batch of envs together, so Diffusion Policy draws different
noise and single episodes can end differently. The check is therefore: identical start states,
per-episode agreement reported (not required to be 100%), and success rates whose 95% intervals
overlap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pushtbench.evaluate import N_EVAL_EPISODES, TEST_SEED_START  # noqa: E402
from pushtbench.results import rel, results_dir, wilson_interval, write_json  # noqa: E402


def start_states(n_episodes: int = N_EVAL_EPISODES, batch_size: int = 10) -> float:
    """Largest difference (env pixels) between our start states and lerobot-eval's, over the test seeds."""
    import numpy as np
    from lerobot.envs.configs import PushtEnv
    from lerobot.envs.factory import make_env

    from pushtbench.envs import make_raw_env

    ours = make_raw_env("keypoints")
    made = make_env(PushtEnv(obs_type="environment_state_agent_pos"), n_envs=batch_size)
    vec = next(iter(next(iter(made.values())).values()))  # {suite: {task_id: VectorEnv}}
    worst = 0.0
    for start in range(TEST_SEED_START, TEST_SEED_START + n_episodes, batch_size):
        seeds = list(range(start, start + batch_size))
        theirs, _ = vec.reset(seed=seeds)
        for i, seed in enumerate(seeds):
            mine, _ = ours.reset(seed=seed)
            for key in ("environment_state", "agent_pos"):
                worst = max(worst, float(np.abs(mine[key] - theirs[key][i]).max()))
    vec.close()
    ours.close()
    return worst


def lerobot_episodes(eval_info: dict, start_seed: int = TEST_SEED_START) -> dict[int, dict]:
    """Per-episode results from lerobot-eval's eval_info.json, keyed by the seed each episode used."""
    tasks = eval_info["per_task"]
    if len(tasks) != 1:
        raise ValueError(f"expected one task (Push-T), got {len(tasks)}")
    m = tasks[0]["metrics"]
    rows = zip(m["successes"], m["max_rewards"], m["sum_rewards"], strict=True)
    return {
        start_seed + i: {"success": bool(s), "max_reward": float(mx), "sum_reward": float(sm)}
        for i, (s, mx, sm) in enumerate(rows)
    }


def compare(ours: dict, lerobot: dict, start_seed: int = TEST_SEED_START) -> dict:
    """Join per-episode results by seed. `ours` is an eval_details JSON, `lerobot` an eval_info.json."""
    a = {int(e["seed"]): e for e in ours["per_episode"]}
    b = lerobot_episodes(lerobot, start_seed)
    if set(a) != set(b):
        raise ValueError(
            f"different seeds: only ours {sorted(set(a) - set(b))}, only lerobot {sorted(set(b) - set(a))}"
        )
    seeds = sorted(a)
    both = sum(a[s]["success"] and b[s]["success"] for s in seeds)
    ours_only = sum(a[s]["success"] and not b[s]["success"] for s in seeds)
    lerobot_only = sum(b[s]["success"] and not a[s]["success"] for s in seeds)
    n = len(seeds)

    def rate(k: int) -> dict:
        lo, hi = wilson_interval(k, n)
        return {"successes": k, "rate": k / n, "ci_low": lo, "ci_high": hi}

    ours_rate, lerobot_rate = rate(both + ours_only), rate(both + lerobot_only)
    return {
        "n_episodes": n,
        "seeds": [seeds[0], seeds[-1]],
        "ours": ours_rate,
        "lerobot_eval": lerobot_rate,
        "intervals_overlap": ours_rate["ci_low"] <= lerobot_rate["ci_high"]
        and lerobot_rate["ci_low"] <= ours_rate["ci_high"],
        "per_episode_agreement": (n - ours_only - lerobot_only) / n,
        "success_both": both,
        "success_ours_only": ours_only,
        "success_lerobot_only": lerobot_only,
        "mean_abs_max_reward_diff": sum(abs(a[s]["max_reward"] - b[s]["max_reward"]) for s in seeds) / n,
        "disagreeing_seeds": [s for s in seeds if bool(a[s]["success"]) != bool(b[s]["success"])],
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("start-states", help="compare the 50 test start states with lerobot-eval's (CPU)")
    c = sub.add_parser("compare", help="compare per-episode results of the same policy")
    c.add_argument("ours", type=Path, help="results/eval_details/<run_id>__<step>.json")
    c.add_argument("lerobot", type=Path, help="lerobot-eval's <output_dir>/eval_info.json")
    c.add_argument("--seed", type=int, default=TEST_SEED_START, help="the --seed lerobot-eval ran with")
    args = ap.parse_args(argv)

    if args.cmd == "start-states":
        worst = start_states()
        print(f"{N_EVAL_EPISODES} test seeds: max start-state difference vs lerobot-eval = {worst} px")
        sys.exit(0 if worst == 0.0 else 1)

    out = compare(json.loads(args.ours.read_text()), json.loads(args.lerobot.read_text()), args.seed)
    out["ours_file"], out["lerobot_file"] = rel(args.ours), rel(args.lerobot)
    write_json(out, results_dir() / "crosscheck_lerobot_eval.json")
    o, lr = out["ours"], out["lerobot_eval"]
    print(
        f"ours {o['rate']:.0%} [{o['ci_low']:.0%}-{o['ci_high']:.0%}] vs lerobot-eval {lr['rate']:.0%} "
        f"[{lr['ci_low']:.0%}-{lr['ci_high']:.0%}]; intervals overlap: {out['intervals_overlap']}; "
        f"per-episode agreement {out['per_episode_agreement']:.0%}"
    )


if __name__ == "__main__":
    main()
