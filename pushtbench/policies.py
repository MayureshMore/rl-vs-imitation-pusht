"""Thin adapters so every method plugs into the same evaluator.

Each policy has ``obs`` ("keypoints" or "pixels"), ``reset()`` and ``act(raw_obs)``.
``act`` gets the raw gym-pusht observation and returns a raw env action (pixels, 0..512).
All normalisation lives in the adapter, so the evaluator never changes between methods.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .envs import action_from_unit, keypoint_obs_to_vec


class RandomPolicy:
    obs = "keypoints"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, raw_obs) -> np.ndarray:
        return self.rng.uniform(0, 512, size=2).astype(np.float32)


class SB3Policy:
    """A trained SAC or PPO model (deterministic actions)."""

    obs = "keypoints"

    def __init__(self, model=None, path: str | Path | None = None, algo: str | None = None):
        if model is None:
            from stable_baselines3 import PPO, SAC

            cls = {"sac": SAC, "ppo": PPO}[algo]
            model = cls.load(str(path), device="cpu")
        self.model = model

    def reset(self) -> None:
        pass

    def act(self, raw_obs) -> np.ndarray:
        vec = keypoint_obs_to_vec(raw_obs["environment_state"], raw_obs["agent_pos"])
        u, _ = self.model.predict(vec, deterministic=True)
        return action_from_unit(u)


class BCPolicy:
    """Plain behaviour cloning MLP on keypoints (see ``bc.py``)."""

    obs = "keypoints"

    def __init__(self, net: torch.nn.Module | None = None, path: str | Path | None = None):
        if net is None:
            from .bc import load_bc

            net = load_bc(path)
        self.net = net.eval()

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def act(self, raw_obs) -> np.ndarray:
        vec = keypoint_obs_to_vec(raw_obs["environment_state"], raw_obs["agent_pos"])
        u = self.net(torch.as_tensor(vec)[None]).numpy()[0]
        return action_from_unit(u)


class LeRobotPolicy:
    """A LeRobot checkpoint (Diffusion Policy, ACT, ...), run with LeRobot's own processors.

    Mirrors ``lerobot-eval``: ``preprocess_observation`` -> policy preprocessor ->
    ``select_action`` -> postprocessor. The Push-T env pre/post processors are identity steps.
    Checkpoints saved before LeRobot 0.4 have to be migrated first (scripts/eval_pretrained.sh).
    """

    def __init__(self, path: str | Path, device: str | None = None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import PushtEnv
        from lerobot.policies.factory import make_policy, make_pre_post_processors

        path = str(path)
        device = device or _best_device()
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path = path
        cfg.device = device
        inputs = set(cfg.input_features)
        if "observation.image" in inputs:
            self.obs = "pixels"
        elif "observation.environment_state" in inputs:
            self.obs = "keypoints"
        else:
            raise ValueError(f"can't tell which Push-T observation {path} expects: {inputs}")
        env_cfg = PushtEnv(obs_type="pixels_agent_pos" if self.obs == "pixels" else "environment_state_agent_pos")
        self.policy = make_policy(cfg, env_cfg=env_cfg)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        check_norm_stats(self.pre, self.post, path=path)
        self.device = device
        self.type = cfg.type

    def reset(self) -> None:
        self.policy.reset()

    @torch.inference_mode()
    def act(self, raw_obs) -> np.ndarray:
        from lerobot.envs.utils import preprocess_observation

        if self.obs == "pixels":
            raw = {"pixels": raw_obs["pixels"], "agent_pos": raw_obs["agent_pos"]}
        else:
            raw = {"environment_state": raw_obs["environment_state"], "agent_pos": raw_obs["agent_pos"]}
        batch = preprocess_observation(raw)
        batch = self.pre(batch)
        action = self.post(self.policy.select_action(batch))
        return action.to("cpu").numpy().reshape(-1)[:2].astype(np.float32)


def check_norm_stats(*pipelines, path: str = "") -> None:
    """Refuse a checkpoint whose (un)normalizer has no stats for a feature it should normalize.

    LeRobot's normalizer passes such a feature through unchanged, so the policy runs but its actions
    are in normalized units: a checkpoint migrated without its stats outputs (1, 1) px on every step
    and silently scores 0%.
    """
    from lerobot.configs.types import NormalizationMode

    for pipe in pipelines:
        for step in getattr(pipe, "steps", []):
            if not hasattr(step, "norm_map") or not hasattr(step, "features"):
                continue
            stats = getattr(step, "_tensor_stats", None) or {}
            missing = [
                key
                for key, feat in step.features.items()
                if step.norm_map.get(feat.type, NormalizationMode.IDENTITY) != NormalizationMode.IDENTITY
                and key not in stats
            ]
            if missing:
                raise ValueError(f"{path}: {type(step).__name__} has no normalization stats for {missing}")


def _best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_policy(kind: str, path: str | None = None, algo: str | None = None, device: str | None = None):
    if kind == "random":
        return RandomPolicy()
    if kind == "sb3":
        return SB3Policy(path=path, algo=algo)
    if kind == "bc":
        return BCPolicy(path=path)
    if kind == "lerobot":
        return LeRobotPolicy(path, device=device)
    raise ValueError(f"unknown policy kind {kind!r}")
