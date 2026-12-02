import importlib.util

import pytest

from pushtbench.results import REPO_ROOT

spec = importlib.util.spec_from_file_location("crosscheck", REPO_ROOT / "scripts" / "crosscheck_lerobot_eval.py")
crosscheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crosscheck)


def _ours(successes, max_rewards):
    pairs = zip(successes, max_rewards, strict=True)
    return {"per_episode": [{"seed": 1000 + k, "success": s, "max_reward": r} for k, (s, r) in enumerate(pairs)]}


def _eval_info(successes, max_rewards, n_tasks=1):
    """The shape lerobot-eval 0.4.4 writes to eval_info.json (eval_policy_all): no seeds, episode order."""
    metrics = {
        "sum_rewards": [10.0 * r for r in max_rewards],
        "max_rewards": list(max_rewards),
        "successes": list(successes),
        "video_paths": [],
    }
    task = {"task_group": "pusht", "task_id": 0, "metrics": metrics}
    return {"per_task": [task] * n_tasks, "per_group": {}, "overall": {}}


def test_fixture_matches_lerobot_eval_keys():
    """If LeRobot renames what eval_info.json holds per task, this fails before the GPU run does."""
    lerobot_eval = pytest.importorskip("lerobot.scripts.lerobot_eval")
    assert set(_eval_info([True], [1.0])["per_task"][0]["metrics"]) == set(lerobot_eval.ACC_KEYS)


def test_compare_rebuilds_seeds_in_episode_order():
    ours = _ours([True, True, False, False], [1.0, 1.0, 0.5, 0.2])
    theirs = _eval_info([True, False, True, False], [1.0, 0.8, 1.0, 0.2])
    out = crosscheck.compare(ours, theirs)
    assert (out["success_both"], out["success_ours_only"], out["success_lerobot_only"]) == (1, 1, 1)
    assert out["per_episode_agreement"] == 0.5
    assert out["disagreeing_seeds"] == [1001, 1002]
    assert out["seeds"] == [1000, 1003]
    assert out["ours"]["successes"] == out["lerobot_eval"]["successes"] == 2
    assert out["intervals_overlap"]
    assert out["mean_abs_max_reward_diff"] == pytest.approx((0.2 + 0.5) / 4)


def test_compare_uses_the_given_start_seed():
    with pytest.raises(ValueError, match="different seeds"):
        crosscheck.compare(_ours([True], [1.0]), _eval_info([True], [1.0]), start_seed=2000)


def test_compare_refuses_several_tasks():
    with pytest.raises(ValueError, match="one task"):
        crosscheck.compare(_ours([True], [1.0]), _eval_info([True], [1.0], n_tasks=2))


def test_start_states_match_lerobot_eval():
    """Our 50 test episodes start exactly where `lerobot-eval --seed=1000` starts them."""
    pytest.importorskip("lerobot.envs.factory")
    assert crosscheck.start_states() == 0.0
