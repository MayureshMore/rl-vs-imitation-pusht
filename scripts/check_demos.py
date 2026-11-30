"""Check that the Push-T demos and the simulator agree, and how good the demos are.

    python scripts/check_demos.py            # writes results/demo_check.json

1. Replays every demo's actions from its first frame (via reset_to_keypoints) and reports the
   largest keypoint error. Small = the dataset is this simulator's own state.
2. Checks that `next.reward` equals the env reward clip(coverage(t+1) / 0.95, 0, 1).
3. Reports how much of the goal each demo covers, and how many cross the env's 95% success line,
   including after the final action (whose result the dataset doesn't store).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.demos import KEYPOINTS_REPO, load_frames
from pushtbench.envs import (
    SUCCESS_THRESHOLD,
    _goal_vertices,
    coverage_from_keypoints,
    make_raw_env,
    reset_to_keypoints,
)
from pushtbench.results import results_dir, write_json

df = load_frames(KEYPOINTS_REPO)
env = make_raw_env("keypoints")
env.reset(seed=0)
goal = _goal_vertices(env.unwrapped)

replay_err, cov_after_last, max_cov_recorded, reward_err, lengths = [], [], [], [], []
for _ep, d in df.groupby("episode_index"):
    es = np.stack(d["observation.environment_state"].to_numpy()).astype(np.float64)
    st = np.stack(d["observation.state"].to_numpy()).astype(np.float64)
    ac = np.stack(d["action"].to_numpy()).astype(np.float64)
    rw = d["next.reward"].to_numpy()
    lengths.append(len(d))
    cov = np.array([coverage_from_keypoints(k, goal) for k in es])
    max_cov_recorded.append(cov.max())
    reward_err.append(np.abs(np.clip(cov[1:] / SUCCESS_THRESHOLD, 0, 1) - rw[:-1]).max() if len(d) > 1 else 0.0)
    reset_to_keypoints(env, es[0], st[0])
    err = 0.0
    for t in range(1, len(es)):
        obs, *_ = env.step(ac[t - 1])
        err = max(err, float(np.abs(obs["environment_state"] - es[t]).max()))
    _, _, _, _, info = env.step(ac[-1])
    replay_err.append(err)
    cov_after_last.append(float(info["coverage"]))

replay_err = np.array(replay_err)
cov_after_last = np.array(cov_after_last)
max_cov_recorded = np.array(max_cov_recorded)
summary = {
    "episodes": int(len(lengths)),
    "frames": int(len(df)),
    "episode_length": {"min": int(np.min(lengths)), "median": float(np.median(lengths)), "max": int(np.max(lengths))},
    "replay_max_keypoint_error_px": {
        "median": float(np.median(replay_err)),
        "max": float(replay_err.max()),
        "episodes_within_1px": int((replay_err < 1).sum()),
    },
    "next_reward_max_abs_error": float(np.max(reward_err)),
    "dataset_success_flags": int(df["next.success"].sum()),
    "max_coverage_in_recorded_frames": {
        "min": float(max_cov_recorded.min()),
        "median": float(np.median(max_cov_recorded)),
        "max": float(max_cov_recorded.max()),
    },
    "coverage_after_final_action": {
        "median": float(np.median(cov_after_last)),
        "max": float(cov_after_last.max()),
        "episodes_above_95pct": int((cov_after_last > SUCCESS_THRESHOLD).sum()),
    },
}
write_json(summary, results_dir() / "demo_check.json")
print(json.dumps(summary, indent=1))
n_ok = summary["coverage_after_final_action"]["episodes_above_95pct"]
print(f"\n{n_ok}/{len(lengths)} demos ({n_ok / len(lengths):.1%}) end above the env's 95% success threshold.")
