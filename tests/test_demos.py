"""Checks on the human demos. Needs the (cached) lerobot/pusht_keypoints dataset, ~2 MB."""

import numpy as np
import pytest
from conftest import hub_available

from pushtbench.demos import N_EPISODES, load_bc_pairs, load_demo_transitions, load_frames, make_subsets
from pushtbench.envs import SUCCESS_THRESHOLD, _goal_vertices, coverage_from_keypoints, make_raw_env, reset_to_keypoints

needs_data = pytest.mark.skipif(not hub_available(), reason="lerobot/pusht_keypoints not reachable")


def test_subsets_are_nested_and_sized():
    s = make_subsets()
    assert {k: len(v) for k, v in s.items()} == {"0.10": 21, "0.25": 52, "0.50": 103, "1.00": 206}
    assert set(s["0.10"]) <= set(s["0.25"]) <= set(s["0.50"]) <= set(s["1.00"]) == set(range(N_EPISODES))
    assert make_subsets() == s  # fixed by the seed


@needs_data
def test_transition_shapes_and_ranges():
    d = load_demo_transitions([0, 1, 2])
    assert d.obs.shape[1] == 18 and d.actions.shape[1] == 2 and len(d) == len(d.next_obs) == len(d.rewards)
    assert np.all(np.abs(d.actions) <= 1.0) and np.all(np.abs(d.obs) < 1.1)
    assert d.n_episodes == 3
    obs, act, n = load_bc_pairs([0, 1, 2])
    assert len(obs) == len(d) + 3  # BC keeps each episode's last frame


@needs_data
def test_dataset_reward_is_env_reward_of_next_state():
    df = load_frames()
    env = make_raw_env("keypoints")
    env.reset(seed=0)
    goal = _goal_vertices(env.unwrapped)
    d = df[df["episode_index"] == 7]
    es = np.stack(d["observation.environment_state"].to_numpy())
    cov = np.array([coverage_from_keypoints(k, goal) for k in es])
    assert np.allclose(np.clip(cov[1:] / SUCCESS_THRESHOLD, 0, 1), d["next.reward"].to_numpy()[:-1], atol=1e-5)


@needs_data
def test_demo_replays_in_the_simulator():
    df = load_frames()
    d = df[df["episode_index"] == 42]
    es = np.stack(d["observation.environment_state"].to_numpy()).astype(np.float64)
    st = np.stack(d["observation.state"].to_numpy()).astype(np.float64)
    ac = np.stack(d["action"].to_numpy()).astype(np.float64)
    env = make_raw_env("keypoints")
    reset_to_keypoints(env, es[0], st[0])
    for t in range(1, len(es)):
        obs, *_ = env.step(ac[t - 1])
    assert np.abs(obs["environment_state"] - es[-1]).max() < 1.0
