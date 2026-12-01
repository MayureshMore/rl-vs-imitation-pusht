"""Stable-Baselines3 pieces shared by the RL, hybrid and bandit scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from .envs import make_rl_env
from .evaluate import evaluate_and_log, summary_line
from .policies import SB3Policy
from .results import REPO_ROOT, Stopwatch, device_name, rel
from .tracking import log_wandb

ALGOS = {"sac": SAC, "ppo": PPO}


def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return yaml.safe_load(p.read_text())


def make_vec(cfg: dict, shaping: str, seed: int):
    gamma = cfg["hyperparams"].get("gamma", 0.99)
    return make_vec_env(lambda: make_rl_env(shaping=shaping, gamma=gamma), n_envs=cfg.get("n_envs", 1), seed=seed)


def build_model(cfg: dict, env, seed: int, tb_dir: str | None = None, **overrides):
    algo = cfg["algo"]
    kwargs = dict(cfg["hyperparams"])
    kwargs.update(overrides)
    policy_kwargs = dict(cfg.get("policy_kwargs", {}))
    return ALGOS[algo](
        "MlpPolicy",
        env,
        seed=seed,
        policy_kwargs=policy_kwargs,
        verbose=0,
        tensorboard_log=tb_dir,
        device="cpu",
        **kwargs,
    )


class PeriodicEval(BaseCallback):
    """Runs the shared 50-episode test eval every ``eval_every`` env steps (and at step 0).

    Training wall-clock is paused during evaluation, so ``train_hours`` is training only.
    Each eval also saves a checkpoint, which the GIF script can pick up later.
    """

    def __init__(
        self,
        eval_every: int,
        meta: dict,
        out_dir: Path,
        stopwatch: Stopwatch,
        wandb_run=None,
        n_episodes: int = 50,
        env_step_offset: int = 0,
    ):
        super().__init__()
        self.eval_every = eval_every
        self.meta = meta
        self.out_dir = out_dir
        self.sw = stopwatch
        self.run = wandb_run
        self.n_episodes = n_episodes
        self.offset = env_step_offset
        self.next_eval = 0
        self.history: list[dict] = []

    def _evaluate(self) -> None:
        self.sw.stop()
        steps = self.offset + self.num_timesteps
        ckpt = self.out_dir / "checkpoints" / f"step_{steps:09d}.zip"
        self.model.save(ckpt)
        meta = dict(self.meta, env_steps=steps, train_hours=round(self.sw.hours, 5), checkpoint=rel(ckpt))
        res = evaluate_and_log(SB3Policy(self.model), meta, n_episodes=self.n_episodes)
        self.history.append({"env_steps": steps, **{k: res[k] for k in ("success_rate", "avg_max_reward")}})
        log_wandb(
            self.run,
            {
                "eval/success_rate": res["success_rate"],
                "eval/avg_max_reward": res["avg_max_reward"],
                "eval/avg_sum_reward": res["avg_sum_reward"],
                "eval/avg_ep_len": res["avg_ep_len"],
                "compute/train_hours": self.sw.hours,
            },
            step=steps,
        )
        print(
            f"[{self.meta['run_id']}] {steps:>9,} steps | {self.sw.hours * 60:6.1f} train-min | {summary_line(res)}",
            flush=True,
        )
        self.next_eval += self.eval_every
        self.sw.start()

    def _on_training_start(self) -> None:
        if self.num_timesteps >= self.next_eval:
            self._evaluate()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
        return True

    def final(self) -> None:
        if not self.history or self.history[-1]["env_steps"] != self.offset + self.num_timesteps:
            self._evaluate()


class FreezeActor(BaseCallback):
    """Keeps the actor frozen for the first ``steps`` env steps while the critic catches up.

    A BC-initialised actor paired with a random critic gets dragged towards whatever the random
    critic likes, which can undo the BC in the first few thousand updates. Freezing the actor
    until the critic has seen the BC policy's own data avoids that.

    SAC's entropy coefficient is held at its starting value for the same steps. BC leaves the
    actor with a narrow spread, below SAC's target entropy, and a frozen actor can't widen it, so
    the automatic tuning kept raising the coefficient: 1.4 to 241 in the first 22k steps of the
    first BC→SAC runs. The critic's loss blew up with it, and the actor lost the BC policy as soon
    as it was unfrozen.
    """

    def __init__(self, params: list[torch.nn.Parameter], steps: int):
        super().__init__()
        self.params = params
        self.steps = steps
        self.frozen = False
        self._log_ent_coef0 = None

    def _set(self, frozen: bool) -> None:
        for p in self.params:
            p.requires_grad_(not frozen)
        self.frozen = frozen

    def _on_training_start(self) -> None:
        if self.steps > 0:
            self._set(True)
            log_ent_coef = getattr(self.model, "log_ent_coef", None)  # SAC with ent_coef="auto"
            if log_ent_coef is not None:
                self._log_ent_coef0 = log_ent_coef.detach().clone()

    def _on_step(self) -> bool:
        if self.frozen and self._log_ent_coef0 is not None:
            with torch.no_grad():
                self.model.log_ent_coef.copy_(self._log_ent_coef0)
        if self.frozen and self.num_timesteps >= self.steps:
            self._set(False)
            if self._log_ent_coef0 is not None:
                self.model.ent_coef_optimizer.state.clear()  # drop Adam momentum from the frozen phase
            print(f"  actor and entropy coefficient unfrozen at {self.num_timesteps:,} env steps", flush=True)
        return True


def actor_params(model) -> list[torch.nn.Parameter]:
    if isinstance(model, SAC):
        return list(model.actor.parameters())
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    if hasattr(pol, "log_std"):
        params.append(pol.log_std)
    return params


def bc_pretrain_sb3(
    model,
    obs: np.ndarray,
    act: np.ndarray,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    ppo_log_std_init: float | None = None,
) -> list[float]:
    """Behaviour-clone the demos into the SB3 actor in place.

    SAC: MSE on the squashed mean, plus a small likelihood term so the log-std head also starts
    at the demos' spread. PPO: MSE on the Gaussian mean, then the log-std is set to a small value
    so early exploration stays close to the BC policy.
    """
    from .bc import fit_regression

    if isinstance(model, SAC):
        actor = model.actor

        def forward(o):
            return actor(o, deterministic=True)

        def nll(o, a):
            mean, log_std, _ = actor.get_action_dist_params(o)
            dist = actor.action_dist.proba_distribution(mean, log_std)
            return -0.01 * dist.log_prob(a.clamp(-0.99, 0.99)).mean()

        curve = fit_regression(forward, list(actor.parameters()), obs, act, steps, batch_size, lr, seed, extra_loss=nll)
    else:
        pol = model.policy

        def forward(o):
            latent = pol.mlp_extractor.forward_actor(pol.extract_features(o, pol.pi_features_extractor))
            return pol.action_net(latent)

        params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
        curve = fit_regression(forward, params, obs, act, steps, batch_size, lr, seed)
        if ppo_log_std_init is not None:
            with torch.no_grad():
                pol.log_std.fill_(ppo_log_std_init)
    return curve


class DemoMixReplayBuffer(ReplayBuffer):
    """Replay buffer that draws a fixed share of every batch from the demos (as in RLPD).

    Putting demos into a plain FIFO buffer dilutes them: 25k demo transitions are 2.5% of a 1M
    buffer. Sampling ``demo_ratio`` of each batch from a separate demo store keeps them useful for
    the whole run.
    """

    def __init__(self, *args, demo_ratio: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.demo_ratio = demo_ratio
        self.demo = None

    def set_demos(self, obs, actions, next_obs, rewards, dones) -> None:
        to = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.device)
        self.demo = {
            "observations": to(obs),
            "actions": to(actions),
            "next_observations": to(next_obs),
            "rewards": to(rewards).reshape(-1, 1),
            "dones": to(dones).reshape(-1, 1),
        }

    def sample(self, batch_size: int, env=None):
        if self.demo is None or self.demo_ratio <= 0:
            return super().sample(batch_size, env)
        n_demo = int(round(batch_size * self.demo_ratio))
        online = super().sample(batch_size - n_demo, env)
        idx = torch.randint(0, len(self.demo["observations"]), (n_demo,), device=self.device)
        merged = {}
        for field in online._fields:
            val = getattr(online, field)
            if val is None:
                merged[field] = None
                continue
            if field not in self.demo:
                raise RuntimeError(f"demo buffer has no '{field}' (n-step buffers are not supported)")
            merged[field] = torch.cat([val, self.demo[field][idx]], dim=0)
        return type(online)(**merged)


def run_meta(
    run_id: str, method: str, family: str, seed: int, n_demos: int = 0, demo_frac: float | str = "", notes: str = ""
) -> dict:
    return {
        "run_id": run_id,
        "method": method,
        "family": family,
        "seed": seed,
        "obs": "keypoints",
        "n_demos": n_demos,
        "demo_frac": demo_frac,
        "device": device_name("cpu"),
        "notes": notes,
    }
