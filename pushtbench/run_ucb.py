"""Spend one RL training budget across 4 reward-shaping variants: UCB1 vs an even split.

Each arm is its own SAC learner on its own shaped reward, all with the same seed. A pull trains
that arm for one chunk of env steps, then scores it on the validation seeds (not the test seeds)
with the env's own reward. UCB1 picks the next arm from those scores; the even split gives every
arm the same number of chunks in round-robin order.

At the end every arm goes through the shared 50-episode test eval, and the arm with the best
last validation score counts as the policy that method "found" with the budget.

    python -m pushtbench.run_ucb --mode ucb --seed 0
    python -m pushtbench.run_ucb --mode even --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import torch

from .envs import SHAPING_VARIANTS
from .evaluate import VAL_SEED_START, evaluate_and_log, run_episodes, summary_line
from .policies import SB3Policy
from .results import Stopwatch, append_eval_row, rel, results_dir, run_dir, wandb_run_id, write_json
from .rl import build_model, load_config, make_vec, run_meta
from .tracking import finish_wandb, init_wandb, log_wandb
from .ucb import UCB1

UCB_COLUMNS = [
    "timestamp",
    "mode",
    "seed",
    "pull",
    "arm",
    "arm_steps",
    "total_steps",
    "val_success_rate",
    "val_avg_max_reward",
    "score",
    "ucb_scores",
    "counts",
    "train_hours_total",
]


def ucb_log_path():
    return results_dir() / "ucb_log.csv"


def _log_pull(row: dict) -> None:
    path = ucb_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=UCB_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in UCB_COLUMNS})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["ucb", "even"], required=True)
    ap.add_argument("--config", default="configs/ucb.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-budget", type=int, help="override total env steps")
    ap.add_argument("--chunk-steps", type=int, help="override env steps per pull")
    ap.add_argument("--val-episodes", type=int, help="override validation episodes per pull")
    ap.add_argument("--test-episodes", type=int, default=50)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default=None)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    ucfg = load_config(args.config)
    cfg = load_config(ucfg["algo_config"])
    arms = list(ucfg["arms"])
    for a in arms:
        if a not in SHAPING_VARIANTS:
            raise KeyError(f"unknown shaping arm {a!r}; have {sorted(SHAPING_VARIANTS)}")
    budget = args.total_budget or ucfg["total_budget"]
    chunk = args.chunk_steps or ucfg["chunk_steps"]
    val_eps = args.val_episodes or ucfg["val_episodes"]
    metric = ucfg["arm_metric"]
    n_pulls = budget // chunk
    if n_pulls < len(arms):
        raise ValueError(f"budget {budget} allows {n_pulls} pulls, fewer than {len(arms)} arms")
    if args.mode == "even" and n_pulls % len(arms):
        raise ValueError(f"even split needs pulls ({n_pulls}) divisible by arms ({len(arms)})")

    run_id = f"{args.mode}_s{args.seed}"
    out = run_dir(run_id)
    run = init_wandb(
        run_id,
        group=f"bandit_{args.mode}",
        config={"ucb_config": ucfg, "algo_config": cfg, "args": vars(args)},
        mode=args.wandb,
        out_dir=str(out),
    )

    learners, watches, steps = {}, {}, {}
    for arm in arms:
        env = make_vec(cfg, arm, args.seed)
        learners[arm] = build_model(cfg, env, args.seed, buffer_size=min(cfg["hyperparams"]["buffer_size"], budget))
        watches[arm] = Stopwatch()
        steps[arm] = 0
    bandit = UCB1(len(arms), c=ucfg["ucb"]["c"], value=ucfg["ucb"]["value"])
    last_val: dict[str, dict] = {}

    t_start = time.perf_counter()
    for pull in range(n_pulls):
        if args.mode == "ucb":
            arm_i = bandit.select()
            scores_before = bandit.scores()
        else:
            arm_i, scores_before = pull % len(arms), []
        arm = arms[arm_i]
        watches[arm].start()
        learners[arm].learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        watches[arm].stop()
        steps[arm] += chunk
        val = run_episodes(SB3Policy(learners[arm]), n_episodes=val_eps, seed_start=VAL_SEED_START)
        score = float(val[metric])
        if args.mode == "ucb":
            bandit.update(arm_i, score)
        last_val[arm] = {"score": score, "success_rate": val["success_rate"], "avg_max_reward": val["avg_max_reward"]}
        total_steps = (pull + 1) * chunk
        hours = sum(w.hours for w in watches.values())
        _log_pull(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": args.mode,
                "seed": args.seed,
                "pull": pull + 1,
                "arm": arm,
                "arm_steps": steps[arm],
                "total_steps": total_steps,
                "val_success_rate": val["success_rate"],
                "val_avg_max_reward": val["avg_max_reward"],
                "score": score,
                "ucb_scores": json.dumps([round(s, 4) if s != float("inf") else "inf" for s in scores_before]),
                "counts": json.dumps([steps[a] // chunk for a in arms]),
                "train_hours_total": round(hours, 5),
            }
        )
        log_wandb(
            run,
            {
                f"val/{arm}/{metric}": score,
                f"val/{arm}/success_rate": val["success_rate"],
                "bandit/arm": arm_i,
                **{f"bandit/pulls/{a}": steps[a] // chunk for a in arms},
                "compute/train_hours": hours,
            },
            step=total_steps,
        )
        print(
            f"[{run_id}] pull {pull + 1:>3}/{n_pulls} arm={arm:<11} arm_steps={steps[arm]:>9,} "
            f"val {metric}={score:.3f} success={val['success_rate'] * 100:.0f}% | "
            f"{(time.perf_counter() - t_start) / 60:.1f} min",
            flush=True,
        )

    # Which arm did this method end up recommending? Best last validation score, ties -> more steps.
    selected = max(last_val, key=lambda a: (last_val[a]["score"], steps[a]))
    total_hours = sum(w.hours for w in watches.values())
    final = {}
    for arm in arms:
        if steps[arm] == 0:
            continue
        learners[arm].save(out / f"{arm}.zip")
        meta = run_meta(f"{run_id}_{arm}", f"{args.mode}_arm", "bandit", args.seed, notes=arm)
        meta.update(config_path=rel(args.config), wandb_run_id=wandb_run_id(run))
        meta.update(env_steps=steps[arm], train_hours=round(watches[arm].hours, 5), checkpoint=rel(out / f"{arm}.zip"))
        res = evaluate_and_log(SB3Policy(learners[arm]), meta, n_episodes=args.test_episodes)
        final[arm] = res
        print(f"[{run_id}] test {arm:<11} ({steps[arm]:,} steps): {summary_line(res)}")
    # The method's own row: the selected arm, charged with the whole budget.
    meta = run_meta(run_id, args.mode, "bandit", args.seed, notes=f"selected={selected}")
    meta.update(config_path=rel(args.config), wandb_run_id=wandb_run_id(run))
    meta.update(env_steps=budget, train_hours=round(total_hours, 5), checkpoint=rel(out / f"{selected}.zip"))
    res = final[selected]
    append_eval_row(
        {
            **meta,
            **{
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
            },
            "eval_seed_start": res["seed_start"],
        }
    )
    write_json(
        {
            "run_id": run_id,
            "mode": args.mode,
            "arms": arms,
            "steps_per_arm": steps,
            "selected": selected,
            "last_val": last_val,
            "bandit": bandit.state_dict() if args.mode == "ucb" else None,
            "train_hours": total_hours,
            "test": {a: {k: r[k] for k in ("success_rate", "avg_max_reward")} for a, r in final.items()},
        },
        out / "bandit.json",
    )
    log_wandb(run, {"test/selected_success_rate": res["success_rate"]}, step=budget)
    print(
        f"[{run_id}] selected {selected}: test success {res['success_rate'] * 100:.0f}% | "
        f"pulls per arm {json.dumps({a: steps[a] // chunk for a in arms})} | {total_hours:.2f} train-hours"
    )
    finish_wandb(run)


if __name__ == "__main__":
    main()
