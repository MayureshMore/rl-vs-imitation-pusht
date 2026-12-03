import numpy as np
import pytest

from pushtbench.envs import (
    SHAPING_VARIANTS,
    RewardShaping,
    _goal_vertices,
    action_from_unit,
    action_to_unit,
    coverage_from_keypoints,
    demo_rewards,
    keypoint_obs_to_vec,
    make_raw_env,
    make_rl_env,
    reset_to_keypoints,
)


def test_rl_env_spaces_and_bounds():
    env = make_rl_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (18,) and obs.dtype == np.float32
    assert env.action_space.low.tolist() == [-1, -1] and env.action_space.high.tolist() == [1, 1]
    for _ in range(50):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.all(np.abs(obs) < 1.2)
        assert 0.0 <= r <= 1.0
        assert "is_success" in info


def test_action_round_trip_and_clipping():
    a = np.array([0.0, 512.0], np.float32)
    assert np.allclose(action_from_unit(action_to_unit(a)), a)
    assert np.allclose(action_from_unit(np.array([2.0, -3.0])), [512.0, 0.0])


def test_obs_vector_matches_raw_env():
    raw, vec = make_raw_env("keypoints"), make_rl_env()
    o_raw, _ = raw.reset(seed=3)
    o_vec, _ = vec.reset(seed=3)
    assert np.allclose(keypoint_obs_to_vec(o_raw["environment_state"], o_raw["agent_pos"]), o_vec)


def test_coverage_from_keypoints_matches_env():
    env = make_raw_env("keypoints")
    rng = np.random.default_rng(0)
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        for _ in range(15):
            obs, _, _, _, info = env.step(rng.uniform(0, 512, 2))
        goal = _goal_vertices(env.unwrapped)
        assert coverage_from_keypoints(obs["environment_state"], goal) == pytest.approx(info["coverage"], abs=1e-9)
        # float32 keypoints (as stored in the dataset) must not crash shapely
        coverage_from_keypoints(obs["environment_state"].astype(np.float32), goal)


def test_reset_to_keypoints_is_exact_where_reset_to_state_is_not():
    env = make_raw_env("keypoints")
    src, _ = env.reset(seed=11)
    for _ in range(10):
        src, *_ = env.step(np.array([300.0, 200.0]))
    kp, agent = src["environment_state"].copy(), src["agent_pos"].copy()
    obs, _ = reset_to_keypoints(env, kp, agent)
    assert np.abs(obs["environment_state"] - kp).max() < 1e-3


def test_shaping_keeps_env_reward_and_adds_success_bonus():
    raw = make_raw_env("keypoints")
    env = RewardShaping(raw, gamma=0.99, **SHAPING_VARIANTS["reach_goal"])
    env.reset(seed=0)
    _, shaped, _, _, info = env.step(np.array([256.0, 256.0]))
    assert "env_reward" in info and 0.0 <= info["env_reward"] <= 1.0
    assert env.success_bonus == pytest.approx(100.0)
    # A block already on the goal: next step succeeds and gets the bonus.
    goal = _goal_vertices(raw.unwrapped)
    reset_to_keypoints(raw, goal.reshape(-1), np.array([50.0, 50.0]))
    env._goal, env._phi = goal, env._potential()
    _, shaped, term, _, info = env.step(np.array([50.0, 50.0]))
    assert info["is_success"] and term
    assert shaped >= 100.0


def test_demo_rewards_match_the_shaping_wrapper():
    r, d = np.array([0.5, 0.9], np.float32), np.array([False, True])
    assert demo_rewards(r, d, "env").tolist() == pytest.approx([0.5, 0.9])
    wrapper = RewardShaping(make_raw_env("keypoints"), gamma=0.99, **SHAPING_VARIANTS["env_success"])
    assert demo_rewards(r, d, "env_success", gamma=0.99).tolist() == pytest.approx([0.5, 0.9 + wrapper.success_bonus])
    for shaping in ("reach", "reach_goal"):
        with pytest.raises(ValueError, match="potential"):
            demo_rewards(r, d, shaping)


def test_demo_buffer_refuses_potential_shaping():
    from pushtbench import train_rl

    with pytest.raises(SystemExit):
        train_rl.main(["--algo", "sac", "--demo-buffer", "--shaping", "reach", "--wandb", "disabled"])


def test_potential_shaping_telescopes():
    raw = make_raw_env("keypoints")
    env = RewardShaping(raw, gamma=1.0, goal_weight=20.0)  # gamma=1: shaping sums to phi(end) - phi(start)
    env.reset(seed=5)
    phi0, total = env._phi, 0.0
    rng = np.random.default_rng(1)
    for _ in range(30):
        _, shaped, term, trunc, info = env.step(rng.uniform(100, 400, 2))
        total += shaped - info["env_reward"]
        if term or trunc:
            break
    assert total == pytest.approx(env._phi - phi0, abs=1e-6)
