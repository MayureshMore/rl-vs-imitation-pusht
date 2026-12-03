"""The shared evaluation: every method in this repo is scored by this file.

Protocol (see docs/eval_protocol.md):
* 50 episodes on the unmodified gym-pusht env, 300-step limit.
* Episode k is reset with seed 1000 + k, the same seeds as `lerobot-eval --seed=1000`, so the
  numbers can be checked against LeRobot's own evaluator. Torch and numpy are reseeded per
  episode, so stochastic policies (Diffusion Policy sampling) are repeatable too.
* Success = the env's own `is_success` flag (coverage > 95%) at any step of the episode.
* Also reported: average sum of env rewards, average max reward (max coverage / 0.95, capped at 1)
  and average episode length. Shaped rewards never enter this file.

Bandit and early-stopping decisions use separate validation seeds (5000 + k), so the
reported test seeds are never used for choosing anything.

CLI examples:
    python -m pushtbench.evaluate --policy random --method random
    python -m pushtbench.evaluate --policy sb3 --algo sac --path outputs/sac_s0/final.zip --method sac --seed 0
    python -m pushtbench.evaluate --policy lerobot --path outputs/pretrained/diffusion_pusht \
        --method pretrained_diffusion --gifs
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .envs import make_raw_env
from .results import REPO_ROOT, append_eval_row, rel, results_dir, wilson_interval, write_json

TEST_SEED_START = 1000
VAL_SEED_START = 5000
N_EVAL_EPISODES = 50
GIF_DIR = Path(os.environ.get("PUSHTBENCH_GIFS", REPO_ROOT / "media" / "gifs"))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def run_episodes(
    policy,
    n_episodes: int = N_EVAL_EPISODES,
    seed_start: int = TEST_SEED_START,
    gif_prefix: str | None = None,
    gif_dir: Path = GIF_DIR,
    gif_size: int = 256,
    progress: bool = False,
    stop_after_gifs: bool = False,
) -> dict:
    """Run the protocol and return summary metrics plus per-episode results.

    With ``gif_prefix`` it also saves ``<prefix>_success.gif`` and ``<prefix>_failure.gif``:
    the first successful and the first failed episode, in seed order.
    """
    env = make_raw_env(policy.obs)
    episodes = []
    gifs: dict[str, dict] = {}
    t0 = time.perf_counter()
    for k in range(n_episodes):
        seed = seed_start + k
        _seed_everything(seed)
        obs, info = env.reset(seed=seed)
        policy.reset()
        want_frames = gif_prefix is not None and len(gifs) < 2
        frames = [env.render()] if want_frames else None
        success, sum_r, max_r, length = False, 0.0, 0.0, 0
        done = False
        while not done:
            action = policy.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            success = success or bool(info.get("is_success", False))
            sum_r += float(reward)
            max_r = max(max_r, float(reward))
            length += 1
            done = terminated or truncated
            if frames is not None:
                frames.append(env.render())
        episodes.append({"seed": seed, "success": success, "sum_reward": sum_r, "max_reward": max_r, "length": length})
        if frames is not None:
            key = "success" if success else "failure"
            if key not in gifs:
                path = gif_dir / f"{gif_prefix}_{key}.gif"
                _save_gif(frames, path, gif_size)
                gifs[key] = {"path": rel(path), "seed": seed, "length": length, "max_reward": max_r}
        if stop_after_gifs and len(gifs) == 2:
            break
        if progress:
            n_succ = sum(e["success"] for e in episodes)
            print(
                f"  episode {k + 1}/{n_episodes} seed={seed} success={success} "
                f"max_reward={max_r:.3f} len={length}  (running {n_succ}/{k + 1})",
                flush=True,
            )
    env.close()

    n_done = len(episodes)
    n_succ = sum(e["success"] for e in episodes)
    lo, hi = wilson_interval(n_succ, n_done)
    return {
        "n_episodes": n_done,
        "seed_start": seed_start,
        "success_rate": n_succ / n_done,
        "success_ci_low": lo,
        "success_ci_high": hi,
        "avg_sum_reward": float(np.mean([e["sum_reward"] for e in episodes])),
        "avg_max_reward": float(np.mean([e["max_reward"] for e in episodes])),
        "avg_ep_len": float(np.mean([e["length"] for e in episodes])),
        "eval_seconds": time.perf_counter() - t0,
        "per_episode": episodes,
        "gifs": gifs,
    }


def _save_gif(frames: list[np.ndarray], path: Path, size: int) -> None:
    import cv2
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    small = [cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in frames]
    imageio.mimsave(path, small, duration=0.1, loop=0)  # 10 fps = the env's control rate


def evaluate_and_log(
    policy,
    meta: dict,
    n_episodes: int = N_EVAL_EPISODES,
    gif_prefix: str | None = None,
    log: bool = True,
    progress: bool = False,
) -> dict:
    """Run the test protocol, append one row to results/evals/<run_id>.csv and save per-episode JSON."""
    res = run_episodes(
        policy, n_episodes=n_episodes, seed_start=TEST_SEED_START, gif_prefix=gif_prefix, progress=progress
    )
    if log:
        row = {k: v for k, v in meta.items()}
        row.update(
            {
                k: res[k]
                for k in (
                    "n_episodes",
                    "success_rate",
                    "success_ci_low",
                    "success_ci_high",
                    "avg_sum_reward",
                    "avg_max_reward",
                    "avg_ep_len",
                )
            }
        )
        row["eval_seed_start"] = TEST_SEED_START
        append_eval_row(row)
        write_json({"meta": meta, **res}, results_dir() / "eval_details" / f"{detail_tag(meta)}.json")
    return res


def detail_tag(meta: dict) -> str:
    """`<run_id>__<step>` for results/eval_details/: the larger of env_steps and train_steps.

    RL rows have env steps (0 at the first eval), IL rows have gradient steps and env_steps = 0.
    "final" only when neither is given.
    """
    steps = [int(meta[k]) for k in ("env_steps", "train_steps") if meta.get(k) not in (None, "")]
    return f"{meta.get('run_id', 'run')}__{max(steps) if steps else 'final'}"


def summary_line(res: dict) -> str:
    return (
        f"success {res['success_rate'] * 100:.1f}% "
        f"[95% CI {res['success_ci_low'] * 100:.0f}-{res['success_ci_high'] * 100:.0f}] | "
        f"avg max reward {res['avg_max_reward']:.3f} | avg sum reward {res['avg_sum_reward']:.1f} | "
        f"avg len {res['avg_ep_len']:.0f} | {res['eval_seconds']:.0f}s"
    )


def main(argv=None) -> None:
    from .policies import load_policy

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, choices=["random", "sb3", "bc", "lerobot"])
    ap.add_argument("--path", help="checkpoint: SB3 .zip, BC .pt, or LeRobot pretrained_model dir / Hub id")
    ap.add_argument("--algo", choices=["sac", "ppo"], help="for --policy sb3")
    ap.add_argument("--device", help="cuda | mps | cpu (LeRobot policies)")
    ap.add_argument("--method", required=True, help="label used in plots and tables, e.g. diffusion, sac")
    ap.add_argument("--family", default="", help="il | rl | hybrid | bandit | baseline")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--seed", default="", help="training seed of this run (for the table, not the eval)")
    ap.add_argument("--n-demos", default="", help="demo episodes used for training")
    ap.add_argument("--demo-frac", default="")
    ap.add_argument("--env-steps", default="", help="env steps used for training")
    ap.add_argument("--train-steps", default="", help="gradient steps used for training")
    ap.add_argument("--train-hours", default="", help="wall-clock training hours")
    ap.add_argument("--train-device", default="", help="where it was trained, e.g. 'cuda:Tesla T4'")
    ap.add_argument("--notes", default="")
    ap.add_argument("--config-path", default="", help="config file the run was trained from")
    ap.add_argument("--dataset-repo", default="", help="Hub dataset of the demos, e.g. lerobot/pusht_keypoints")
    ap.add_argument("--dataset-revision", default="", help="commit SHA of that dataset")
    ap.add_argument("--wandb-run-id", default="", help="W&B run of the training")
    ap.add_argument("--n-episodes", type=int, default=N_EVAL_EPISODES)
    ap.add_argument("--gifs", action="store_true", help="save first success and failure GIFs")
    ap.add_argument("--gif-prefix", help="default: --method")
    ap.add_argument(
        "--no-log",
        action="store_true",
        help="print only, don't write results/ (with --gifs: stop once both GIFs are saved)",
    )
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.n_episodes != N_EVAL_EPISODES and not args.no_log:
        print(f"note: logging a {args.n_episodes}-episode eval; the protocol is {N_EVAL_EPISODES}.")
    policy = load_policy(args.policy, path=args.path, algo=args.algo, device=args.device)
    meta = {
        "run_id": args.run_id or args.method,
        "method": args.method,
        "family": args.family,
        "seed": args.seed,
        "obs": policy.obs,
        "n_demos": args.n_demos,
        "demo_frac": args.demo_frac,
        "env_steps": args.env_steps,
        "train_steps": args.train_steps,
        "train_hours": args.train_hours,
        "device": args.train_device,
        "checkpoint": args.path or "",
        "notes": args.notes,
        "config_path": rel(args.config_path) if args.config_path else "",
        "dataset_repo": args.dataset_repo,
        "dataset_revision": args.dataset_revision,
        "wandb_run_id": args.wandb_run_id,
    }
    gif_prefix = (args.gif_prefix or args.method) if args.gifs else None
    if args.no_log:
        res = run_episodes(
            policy,
            n_episodes=args.n_episodes,
            gif_prefix=gif_prefix,
            progress=not args.quiet,
            stop_after_gifs=gif_prefix is not None,
        )
    else:
        res = evaluate_and_log(policy, meta, n_episodes=args.n_episodes, gif_prefix=gif_prefix, progress=not args.quiet)
    print(f"[{args.method}] {summary_line(res)}")
    if res["gifs"]:
        print("GIFs:", json.dumps(res["gifs"], indent=1))


if __name__ == "__main__":
    main()
