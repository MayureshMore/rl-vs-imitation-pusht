"""Plain behaviour cloning on keypoints: an MLP regressing the demo action with MSE.

It is the baseline that Diffusion Policy improves on. With MSE, when demos solve the same
situation in two different ways (go round the T on the left or on the right), the network learns
the average of the two, which can drive straight into the block. Diffusion Policy instead models
the whole action distribution, predicts a chunk of future actions, and conditions on two frames.

    python -m pushtbench.bc --demo-frac 1.0 --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .envs import KEYPOINT_VEC_DIM


class BCNet(nn.Module):
    def __init__(self, obs_dim: int = KEYPOINT_VEC_DIM, act_dim: int = 2, hidden=(256, 256)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, act_dim), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.hidden = tuple(hidden)

    def forward(self, x):
        return self.net(x)


def fit_regression(
    forward,
    params,
    obs: np.ndarray,
    act: np.ndarray,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    extra_loss=None,
    log_every: int = 0,
) -> list[float]:
    """Minimise MSE(forward(obs), act) (+ optional extra loss) with Adam. Returns the loss curve."""
    g = torch.Generator().manual_seed(seed)
    o = torch.as_tensor(obs, dtype=torch.float32)
    a = torch.as_tensor(act, dtype=torch.float32).clamp(-1.0, 1.0)
    opt = torch.optim.Adam(params, lr=lr)
    curve = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(o), (batch_size,), generator=g)
        pred = forward(o[idx])
        loss = ((pred - a[idx]) ** 2).mean()
        if extra_loss is not None:
            loss = loss + extra_loss(o[idx], a[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps:
            curve.append(float(loss))
        if log_every and step % log_every == 0:
            print(f"  bc step {step}/{steps} loss {float(loss):.5f}", flush=True)
    return curve


def train_bc(obs, act, steps=20_000, batch_size=256, lr=1e-3, seed=0, hidden=(256, 256)):
    torch.manual_seed(seed)
    net = BCNet(hidden=hidden)
    curve = fit_regression(net, net.parameters(), obs, act, steps, batch_size, lr, seed, log_every=5000)
    return net.eval(), curve


def save_bc(net: BCNet, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "hidden": net.hidden, "meta": meta}, path)


def load_bc(path) -> BCNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = BCNet(hidden=ckpt["hidden"])
    net.load_state_dict(ckpt["state_dict"])
    return net.eval()


def main(argv=None) -> None:
    from .demos import KEYPOINTS_REPO, episodes_for_frac, load_bc_pairs
    from .evaluate import evaluate_and_log, summary_line
    from .policies import BCPolicy
    from .results import Stopwatch, device_name, hf_dataset_revision, run_dir, wandb_run_id
    from .tracking import finish_wandb, init_wandb, log_wandb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-episodes", type=int, default=50)
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default=None)
    args = ap.parse_args(argv)

    torch.set_num_threads(2)
    episodes = episodes_for_frac(args.demo_frac)
    obs, act, n_demos = load_bc_pairs(episodes)
    run_id = f"bc_f{args.demo_frac:.2f}_s{args.seed}"
    out = run_dir(run_id)
    run = init_wandb(run_id, group="bc", config=vars(args) | {"n_demos": n_demos}, mode=args.wandb)

    sw = Stopwatch()
    sw.start()
    net, curve = train_bc(obs, act, args.steps, args.batch_size, args.lr, args.seed)
    sw.stop()
    save_bc(net, out / "bc.pt", {"demo_frac": args.demo_frac, "n_demos": n_demos, "seed": args.seed})

    meta = {
        "run_id": run_id,
        "method": "bc",
        "family": "il",
        "seed": args.seed,
        "obs": "keypoints",
        "n_demos": n_demos,
        "demo_frac": args.demo_frac,
        "env_steps": 0,
        "train_steps": args.steps,
        "train_hours": round(sw.hours, 5),
        "device": device_name("cpu"),
        "checkpoint": str(out / "bc.pt"),
        "config_path": "",  # BC has no config file: its settings are CLI args, logged to W&B
        "dataset_repo": KEYPOINTS_REPO,
        "dataset_revision": hf_dataset_revision(KEYPOINTS_REPO),
        "wandb_run_id": wandb_run_id(run),
    }
    res = evaluate_and_log(BCPolicy(net), meta, n_episodes=args.n_episodes)
    log_wandb(
        run,
        {
            "eval/success_rate": res["success_rate"],
            "eval/avg_max_reward": res["avg_max_reward"],
            "train/final_loss": curve[-1],
        },
        step=args.steps,
    )
    finish_wandb(run)
    print(f"[{run_id}] {n_demos} demos, {len(obs)} frames, {sw.hours * 60:.1f} min | {summary_line(res)}")


if __name__ == "__main__":
    main()
