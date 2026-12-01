"""Push-T environment helpers shared by every method.

Two observation types are used:

* ``keypoints`` (gym-pusht ``environment_state_agent_pos``): the 8 corners of the T (16 numbers)
  plus the agent position (2 numbers). RL, behaviour cloning and the hybrids use this. The
  ``lerobot/pusht_keypoints`` dataset stores exactly the same 18 numbers, so demos and RL
  transitions live in one observation space.
* ``pixels`` (gym-pusht ``pixels_agent_pos``): a 96x96 image plus the agent position. The
  imitation-learning policies trained on ``lerobot/pusht`` (and the pretrained Diffusion Policy)
  use this.

Units: the env works in pixels of a 512x512 workspace. For SB3 and BC everything is mapped to
[-1, 1] with ``x / 256 - 1``; the same mapping is applied to demos in ``demos.py``.
"""

from __future__ import annotations

import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
import gymnasium as gym
import numpy as np
import shapely.geometry as sg
from gymnasium import spaces

ENV_ID = "gym_pusht/PushT-v0"
MAX_EPISODE_STEPS = 300  # same as LeRobot's PushtEnv config and the gym-pusht registration
SUCCESS_THRESHOLD = 0.95
HALF_WORKSPACE = 256.0
AGENT_RADIUS = 15.0

OBS_TYPES = {
    "keypoints": "environment_state_agent_pos",
    "pixels": "pixels_agent_pos",
}
KEYPOINT_VEC_DIM = 18


def make_raw_env(obs: str = "keypoints", vis_size: int = 384) -> gym.Env:
    """The unmodified gym-pusht env (TimeLimit 300). The evaluator always runs this."""
    return gym.make(
        ENV_ID,
        obs_type=OBS_TYPES[obs],
        render_mode="rgb_array",
        visualization_width=vis_size,
        visualization_height=vis_size,
        max_episode_steps=MAX_EPISODE_STEPS,
    )


# ── normalisation shared by RL, BC and demos ────────────────────────────────────────────────


def keypoint_obs_to_vec(env_state: np.ndarray, agent_pos: np.ndarray) -> np.ndarray:
    """[16 keypoint coords, 2 agent coords] in [-1, 1] (keypoints can sit slightly outside)."""
    v = np.concatenate([np.asarray(env_state, np.float64), np.asarray(agent_pos, np.float64)], -1)
    return (v / HALF_WORKSPACE - 1.0).astype(np.float32)


def action_to_unit(action: np.ndarray) -> np.ndarray:
    return (np.asarray(action, np.float64) / HALF_WORKSPACE - 1.0).astype(np.float32)


def action_from_unit(u: np.ndarray) -> np.ndarray:
    return ((np.clip(np.asarray(u, np.float64), -1.0, 1.0) + 1.0) * HALF_WORKSPACE).astype(np.float32)


class KeypointVecObs(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = spaces.Box(-2.0, 2.0, (KEYPOINT_VEC_DIM,), np.float32)

    def observation(self, obs):
        return keypoint_obs_to_vec(obs["environment_state"], obs["agent_pos"])


class UnitAction(gym.ActionWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    def action(self, action):
        return action_from_unit(action)


# ── geometry used by reward shaping and the demo checks ─────────────────────────────────────


def _goal_vertices(u) -> np.ndarray:
    goal_body = u.get_goal_pose_body(u.goal_pose)
    return np.array([goal_body.local_to_world(v) for shape in u._block_shapes for v in shape.get_vertices()])


def coverage_from_keypoints(keypoints: np.ndarray, goal_vertices: np.ndarray) -> float:
    """Fraction of the goal T covered by the block, computed from the 8 block keypoints.

    Gives exactly the env's own ``_get_coverage`` (checked in tests). Intersecting rectangle by
    rectangle avoids a shapely topology error that float32 keypoints trigger on the T's shared
    edge.
    """
    k = np.asarray(keypoints, np.float64).reshape(8, 2)
    g = np.asarray(goal_vertices, np.float64).reshape(8, 2)
    block = [sg.Polygon(k[:4]), sg.Polygon(k[4:])]
    goal = [sg.Polygon(g[:4]), sg.Polygon(g[4:])]
    goal_area = sum(p.area for p in goal)
    return sum(gp.intersection(bp).area for gp in goal for bp in block) / goal_area


def reset_to_keypoints(env: gym.Env, keypoints: np.ndarray, agent_pos: np.ndarray, seed=None):
    """Reset so the block sits exactly at ``keypoints`` (e.g. a demo's first frame).

    gym-pusht's ``reset_to_state`` sets the block position first and the angle second, and pymunk
    rotates about the centre of gravity, so passing the pose straight in lands the T up to ~90 px
    away. This solves for the position to pass so the final pose matches.
    """
    u = env.unwrapped
    if not hasattr(u, "block"):
        env.reset(seed=0)
    local = np.array([v for shape in u._block_shapes for v in shape.get_vertices()])
    cog = np.array(u.block.center_of_gravity)
    kp = np.asarray(keypoints, np.float64).reshape(8, 2)
    mk, ml = kp.mean(0), local.mean(0)
    uu, _, vt = np.linalg.svd((local - ml).T @ (kp - mk))
    rot = vt.T @ uu.T
    theta = float(np.arctan2(rot[1, 0], rot[0, 0]))
    origin = mk - rot @ ml
    c, s = np.cos(theta), np.sin(theta)
    pos_to_set = origin - cog + np.array([[c, -s], [s, c]]) @ cog
    state = [float(agent_pos[0]), float(agent_pos[1]), *pos_to_set.tolist(), theta]
    return env.reset(seed=seed, options={"reset_to_state": state})


# ── reward shaping (bandit arms and optional fixes) ─────────────────────────────────────────


SHAPING_VARIANTS: dict[str, dict] = {
    # The env's own reward, untouched. Used by all main RL runs.
    "env": {},
    # Env reward + a terminal bonus on success. The env pays up to 1 per step and ends the episode
    # on success, so with gamma=0.99 hovering just under 95% coverage is worth more than finishing.
    # A bonus of 1/(1-gamma) makes finishing at least as good as hovering forever.
    "env_success": {"success_bonus": "auto"},
    # + potential-based shaping that pulls the agent towards the block.
    "reach": {"success_bonus": "auto", "reach_weight": 5.0},
    # + potential-based shaping that pulls the block's corners towards the goal's corners.
    "reach_goal": {"success_bonus": "auto", "reach_weight": 5.0, "goal_weight": 20.0},
}


def demo_rewards(rewards: np.ndarray, dones: np.ndarray, shaping: str = "env", gamma: float = 0.99) -> np.ndarray:
    """Rewards for recorded demo transitions under a shaping variant, as `RewardShaping` would pay them.

    Demo rewards come from the dataset (`next.reward`, equal to the env's reward), so a variant's
    extra terms have to be added here. The success bonus goes on transitions marked done (success).
    The potential-based terms need the simulator state, so variants with them are refused.
    """
    spec = SHAPING_VARIANTS[shaping]
    if spec.get("reach_weight") or spec.get("goal_weight"):
        raise ValueError(f"shaping {shaping!r} has potential terms, which demo transitions can't get")
    bonus = spec.get("success_bonus", 0.0)
    bonus = 1.0 / (1.0 - gamma) if bonus == "auto" else float(bonus)
    return (np.asarray(rewards, np.float32) + np.float32(bonus) * np.asarray(dones, bool)).astype(np.float32)


class RewardShaping(gym.Wrapper):
    """Adds potential-based shaping F = gamma * phi(s') - phi(s) (Ng et al., 1999) and an
    optional success bonus. The env's own reward is kept in ``info["env_reward"]``, and
    evaluation always uses the env's reward and success flag, never the shaped reward.
    """

    def __init__(
        self,
        env: gym.Env,
        gamma: float = 0.99,
        success_bonus: float | str = 0.0,
        reach_weight: float = 0.0,
        goal_weight: float = 0.0,
    ):
        super().__init__(env)
        self.gamma = gamma
        self.success_bonus = 1.0 / (1.0 - gamma) if success_bonus == "auto" else float(success_bonus)
        self.reach_weight = reach_weight
        self.goal_weight = goal_weight
        self._phi = 0.0
        self._goal = None

    def _potential(self) -> float:
        if self.reach_weight == 0.0 and self.goal_weight == 0.0:
            return 0.0
        u = self.env.unwrapped
        kp = u.get_keypoints(u._block_shapes)
        phi = 0.0
        if self.reach_weight:
            block = sg.MultiPolygon([sg.Polygon(kp[:4]), sg.Polygon(kp[4:])])
            gap = max(0.0, block.distance(sg.Point(*u.agent.position)) - AGENT_RADIUS)
            phi -= self.reach_weight * gap / (2 * HALF_WORKSPACE)
        if self.goal_weight:
            mean_corner_dist = float(np.linalg.norm(kp - self._goal, axis=1).mean())
            phi -= self.goal_weight * mean_corner_dist / (2 * HALF_WORKSPACE)
        return phi

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._goal = _goal_vertices(self.env.unwrapped)
        self._phi = self._potential()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["env_reward"] = float(reward)
        phi_next = 0.0 if terminated else self._potential()
        shaped = float(reward) + self.gamma * phi_next - self._phi
        if info.get("is_success", False):
            shaped += self.success_bonus
        self._phi = phi_next
        return obs, shaped, terminated, truncated, info


def make_rl_env(shaping: str = "env", gamma: float = 0.99, monitor: bool = True) -> gym.Env:
    """Keypoint env for SB3: 18-dim obs and 2-dim action, both in [-1, 1].

    The Monitor sits inside the shaping wrapper, so SB3's ``ep_rew_mean`` is always the env's
    own return.
    """
    env = make_raw_env("keypoints")
    if monitor:
        from stable_baselines3.common.monitor import Monitor

        env = Monitor(env, info_keywords=("is_success",))
    if shaping != "env":
        env = RewardShaping(env, gamma=gamma, **SHAPING_VARIANTS[shaping])
    return KeypointVecObs(UnitAction(env))
