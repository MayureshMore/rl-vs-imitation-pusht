import importlib.util
import json

from pushtbench.results import REPO_ROOT

spec = importlib.util.spec_from_file_location("dvr", REPO_ROOT / "scripts" / "demos_vs_rollouts.py")
dvr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dvr)


def test_episode_stats_counts_the_first_step_above_95():
    assert dvr.episode_stats([0.5, 0.9, 0.96, 0.97]) == {
        "length": 4,
        "max_reward": 1.0,
        "success": True,
        "success_step": 3,
    }
    s = dvr.episode_stats([0.5, 0.855])
    assert not s["success"] and s["success_step"] is None and abs(s["max_reward"] - 0.9) < 1e-9


def test_rollouts_cut_at_demo_lengths(tmp_path):
    details = {
        "meta": {"run_id": "r"},
        "per_episode": [
            {"seed": 1000, "success": True, "max_reward": 1.0, "length": 50},
            {"seed": 1001, "success": True, "max_reward": 1.0, "length": 150},
            {"seed": 1002, "success": False, "max_reward": 0.8, "length": 300},
            {"seed": 1003, "success": False, "max_reward": 0.6, "length": 300},
        ],
    }
    p = tmp_path / "r.json"
    p.write_text(json.dumps(details))
    meta, eps = dvr.rollout_episodes(p)
    s = dvr.summarize(eps, {"median": 100, "max": 200})
    assert meta["run_id"] == "r"
    assert s["success_rate"] == 0.5
    assert s["success_rate_if_cut_at"] == {"median": 0.25, "max": 0.5}
    assert s["success_step_median"] == 100
    assert s["max_reward_median_of_failures"] == 0.7
