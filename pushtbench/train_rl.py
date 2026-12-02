"""Train SAC or PPO on Push-T keypoints, optionally with demos (the hybrids).

Pure RL (the environment's own reward, 3 seeds each):
    python -m pushtbench.train_rl --algo sac --seed 0
    python -m pushtbench.train_rl --algo ppo --seed 0

Hybrids:
    # 1. behaviour cloning on the demos, then RL fine-tuning
    python -m pushtbench.train_rl --algo sac --bc-init --seed 0
    python -m pushtbench.train_rl --algo ppo --bc-init --seed 0
    # 2. SAC with half of every batch drawn from the demos
    python -m pushtbench.train_rl --algo sac --demo-buffer --seed 0
    # both together
    python -m pushtbench.train_rl --algo sac --bc-init --demo-buffer --seed 0

Every ``--eval-every`` env steps the policy goes through the shared 50-episode evaluation, one
row lands in results/evals/<run_id>.csv and a checkpoint is saved under outputs/<run_id>/checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from stable_baselines3.common.callbacks import CallbackList

from .demos import KEYPOINTS_REPO, episodes_for_frac, load_bc_pairs, load_demo_transitions
from .envs import SHAPING_VARIANTS, demo_rewards
from .results import Stopwatch, hf_dataset_revision, rel, run_dir, wandb_run_id, write_json
from .rl import (
    DemoMixReplayBuffer,
    FreezeActor,
    PeriodicEval,
    actor_params,
    bc_pretrain_sb3,
    build_model,
    load_config,
    make_vec,
    run_meta,
)
from .tracking import finish_wandb, init_wandb, log_wandb


def method_name(algo: str, bc_init: bool, demo_buffer: bool, shaping: str) -> str:
    if bc_init and demo_buffer:
        name = f"hybrid_bc_{algo}_demo_buffer"
    elif bc_init:
        name = f"hybrid_bc_{algo}"
    elif demo_buffer:
        name = f"{algo}_demo_buffer"
    else:
        name = algo
    return name if shaping == "env" else f"{name}_{shaping}"


def default_run_id(method: str, seed: int, demo_frac: float | None = None) -> str:
    """`<method>[_f<demo_frac>]_s<seed>` (docs/plan.md section 2.6); IL runs use the same form."""
    return f"{method}_s{seed}" if demo_frac is None else f"{method}_f{demo_frac:.2f}_s{seed}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["sac", "ppo"], required=True)
    ap.add_argument("--config", help="default: configs/rl/<algo>.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shaping", default="env", choices=sorted(SHAPING_VARIANTS))
    ap.add_argument("--total-steps", type=int, help="override total env steps")
    ap.add_argument("--eval-every", type=int, help="override eval interval (env steps)")
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--bc-init", action="store_true", help="behaviour-clone the demos into the actor first")
    ap.add_argument("--demo-buffer", action="store_true", help="SAC only: mix demos into every batch")
    ap.add_argument("--demo-frac", type=float, default=1.0, help="share of the 206 demos to use")
    ap.add_argument("--hybrid-config", default="configs/hybrid.yaml")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads (run seeds in parallel)")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default=None)
    ap.add_argument("--run-id")
    args = ap.parse_args(argv)

    if args.demo_buffer and args.algo != "sac":
        ap.error("--demo-buffer needs an off-policy learner (--algo sac)")
    if args.demo_buffer and {"reach_weight", "goal_weight"} & set(SHAPING_VARIANTS[args.shaping]):
        ap.error("demo transitions can't get potential-based shaping: use --shaping env or env_success")

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config or f"configs/rl/{args.algo}.yaml")
    hcfg = load_config(args.hybrid_config)
    total = args.total_steps or cfg["total_timesteps"]
    eval_every = args.eval_every or cfg["eval_every"]
    uses_demos = args.bc_init or args.demo_buffer
    method = method_name(args.algo, args.bc_init, args.demo_buffer, args.shaping)
    family = "hybrid" if uses_demos else "rl"
    run_id = args.run_id or default_run_id(method, args.seed, args.demo_frac if uses_demos else None)
    out = run_dir(run_id)

    overrides = {}
    if args.algo == "sac":
        overrides["buffer_size"] = min(cfg["hyperparams"].get("buffer_size", total), total)
    if args.demo_buffer:
        overrides["replay_buffer_class"] = DemoMixReplayBuffer
        overrides["replay_buffer_kwargs"] = {"demo_ratio": hcfg["demo_buffer"]["demo_ratio"]}
        overrides["learning_starts"] = hcfg["demo_buffer"]["learning_starts"]
    if args.bc_init and args.algo == "sac":
        # SAC acts uniformly at random until learning_starts, which would throw away the BC actor.
        overrides["learning_starts"] = hcfg["bc_init"]["sac_learning_starts"]

    env = make_vec(cfg, args.shaping, args.seed)
    model = build_model(cfg, env, args.seed, tb_dir=str(out / "tb"), **overrides)

    config_log = {
        "algo_config": cfg,
        "hybrid_config": hcfg if uses_demos else None,
        "args": vars(args),
        "total_steps": total,
        "eval_every": eval_every,
        "overrides": {k: str(v) for k, v in overrides.items()},
    }
    run = init_wandb(run_id, group=method, config=config_log, mode=args.wandb, sync_tensorboard=True, out_dir=str(out))

    sw = Stopwatch()
    sw.start()
    n_demos, bc_curve = 0, None
    if uses_demos:
        episodes = episodes_for_frac(args.demo_frac)
    if args.bc_init:
        b = hcfg["bc_init"]
        obs, act, n_demos = load_bc_pairs(episodes)
        t0 = time.perf_counter()
        bc_curve = bc_pretrain_sb3(
            model, obs, act, b["steps"], b["batch_size"], b["lr"], args.seed, ppo_log_std_init=b.get("ppo_log_std_init")
        )
        print(
            f"[{run_id}] BC pretraining on {n_demos} demos: {time.perf_counter() - t0:.0f}s, "
            f"final loss {bc_curve[-1]:.4f}"
        )
        log_wandb(run, {"bc/final_loss": bc_curve[-1]}, step=0)
    if args.demo_buffer:
        d = load_demo_transitions(episodes)
        rewards = demo_rewards(d.rewards, d.dones, args.shaping, cfg["hyperparams"].get("gamma", 0.99))
        model.replay_buffer.set_demos(d.obs, d.actions, d.next_obs, rewards, d.dones)
        n_demos = d.n_episodes
        print(
            f"[{run_id}] demo buffer: {len(d):,} transitions from {d.n_episodes} demos "
            f"({int(d.dones.sum())} successes), ratio {hcfg['demo_buffer']['demo_ratio']}, "
            f"shaping {args.shaping}"
        )

    meta = run_meta(
        run_id,
        method,
        family,
        args.seed,
        n_demos=n_demos,
        demo_frac=args.demo_frac if uses_demos else "",
        notes=f"shaping={args.shaping}",
    )
    configs = [args.config or f"configs/rl/{args.algo}.yaml"] + ([args.hybrid_config] if uses_demos else [])
    meta.update(
        config_path=";".join(rel(c) for c in configs),
        dataset_repo=KEYPOINTS_REPO if uses_demos else "",
        dataset_revision=hf_dataset_revision(KEYPOINTS_REPO) if uses_demos else "",
        wandb_run_id=wandb_run_id(run),
    )
    evaluator = PeriodicEval(eval_every, meta, out, sw, wandb_run=run, n_episodes=args.eval_episodes)
    callbacks = [evaluator]
    warmup = hcfg["bc_init"]["critic_warmup_steps"] if args.bc_init else 0
    if warmup > 0:
        callbacks.append(FreezeActor(actor_params(model), warmup))

    model.learn(total_timesteps=total, callback=CallbackList(callbacks), tb_log_name="sb3", progress_bar=False)
    evaluator.final()
    sw.stop()
    model.save(out / "final.zip")
    write_json(
        {
            "run_id": run_id,
            "method": method,
            "seed": args.seed,
            "n_demos": n_demos,
            "env_steps": total,
            "train_hours": sw.hours,
            "history": evaluator.history,
            "bc_loss_curve": bc_curve,
            "config": config_log,
        },
        out / "run.json",
    )
    best = max(evaluator.history, key=lambda h: h["success_rate"])
    print(
        f"[{run_id}] done: {sw.hours:.2f} train-hours | final success "
        f"{evaluator.history[-1]['success_rate'] * 100:.0f}% | "
        f"best {best['success_rate'] * 100:.0f}% at {best['env_steps']:,} steps"
    )
    print(json.dumps(evaluator.history[-1]))
    finish_wandb(run)


if __name__ == "__main__":
    main()
