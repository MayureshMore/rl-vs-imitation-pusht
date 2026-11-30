"""Human demos from ``lerobot/pusht_keypoints`` as arrays in the RL observation space.

``lerobot/pusht`` (images) and ``lerobot/pusht_keypoints`` (T corners) are the same 206
episodes and 25,650 frames. Checked against the env (``scripts/check_demos.py``):

* replaying each demo's actions from its first frame reproduces its keypoints to < 1 px, so the
  keypoints are the simulator's own state;
* ``next.reward`` equals the env reward ``clip(coverage(t+1) / 0.95, 0, 1)`` exactly, so demo
  transitions can go straight into an RL replay buffer.

Demo subsets are nested (the 10% set is inside the 25% set, and so on) and fixed by a seed, so
"more demos" only ever adds episodes.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .envs import action_to_unit, keypoint_obs_to_vec

KEYPOINTS_REPO = "lerobot/pusht_keypoints"
IMAGES_REPO = "lerobot/pusht"
N_EPISODES = 206
SUBSET_FRACS = (0.10, 0.25, 0.50, 1.00)
SUBSET_SEED = 0
SUBSETS_PATH = Path(__file__).resolve().parents[1] / "configs" / "il" / "demo_subsets.json"


def load_frames(repo_id: str = KEYPOINTS_REPO):
    """Download (cached) the parquet files and return one DataFrame of frames."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    root = snapshot_download(repo_id, repo_type="dataset", allow_patterns=["meta/*", "data/*"])
    files = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root}/data")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def make_subsets(n_episodes: int = N_EPISODES, fracs=SUBSET_FRACS, seed: int = SUBSET_SEED) -> dict[str, list[int]]:
    order = np.random.default_rng(seed).permutation(n_episodes)
    out = {}
    for f in fracs:
        k = max(1, int(round(f * n_episodes)))
        out[f"{f:.2f}"] = sorted(int(i) for i in order[:k])
    return out


def load_subsets(path: Path = SUBSETS_PATH) -> dict[str, list[int]]:
    if path.exists():
        return json.loads(path.read_text())["subsets"]
    return make_subsets()


def episodes_for_frac(frac: float) -> list[int]:
    subsets = load_subsets()
    key = f"{frac:.2f}"
    if key not in subsets:
        raise KeyError(f"no demo subset for frac={frac}; have {sorted(subsets)}")
    return subsets[key]


@dataclass
class DemoTransitions:
    obs: np.ndarray  # (N, 18) float32 in [-1, 1]
    actions: np.ndarray  # (N, 2) float32 in [-1, 1]
    next_obs: np.ndarray  # (N, 18)
    rewards: np.ndarray  # (N,) env reward of the next state
    dones: np.ndarray  # (N,) True only on success (a real termination, not the end of the demo)
    episode_index: np.ndarray
    n_episodes: int

    def __len__(self) -> int:
        return len(self.obs)


def load_demo_transitions(episodes: list[int] | None = None) -> DemoTransitions:
    """(s, a, r, s', done) tuples from the keypoint demos.

    The last frame of each episode has no recorded next state, so it is dropped from the
    transitions (it is still used for BC via ``load_bc_pairs``).
    """
    df = load_frames(KEYPOINTS_REPO)
    if episodes is not None:
        df = df[df["episode_index"].isin(set(episodes))].reset_index(drop=True)
    es = np.stack(df["observation.environment_state"].to_numpy())
    st = np.stack(df["observation.state"].to_numpy())
    obs = keypoint_obs_to_vec(es, st)
    act = action_to_unit(np.stack(df["action"].to_numpy()))
    ep = df["episode_index"].to_numpy()
    rew = df["next.reward"].to_numpy().astype(np.float32)
    suc = df["next.success"].to_numpy().astype(bool)

    has_next = np.zeros(len(df), bool)
    has_next[:-1] = ep[1:] == ep[:-1]
    idx = np.nonzero(has_next)[0]
    return DemoTransitions(
        obs=obs[idx],
        actions=act[idx],
        next_obs=obs[idx + 1],
        rewards=rew[idx],
        dones=suc[idx],
        episode_index=ep[idx],
        n_episodes=int(len(np.unique(ep))),
    )


def load_bc_pairs(episodes: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """(obs, action) pairs for behaviour cloning, every frame included."""
    df = load_frames(KEYPOINTS_REPO)
    if episodes is not None:
        df = df[df["episode_index"].isin(set(episodes))].reset_index(drop=True)
    es = np.stack(df["observation.environment_state"].to_numpy())
    st = np.stack(df["observation.state"].to_numpy())
    obs = keypoint_obs_to_vec(es, st)
    act = action_to_unit(np.stack(df["action"].to_numpy()))
    return obs, act, int(df["episode_index"].nunique())
