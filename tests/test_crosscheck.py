import importlib.util

import pytest

from pushtbench.results import REPO_ROOT

spec = importlib.util.spec_from_file_location("crosscheck", REPO_ROOT / "scripts" / "crosscheck_lerobot_eval.py")
crosscheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crosscheck)


def _eps(successes, max_rewards):
    return {
        "per_episode": [
            {"seed": 1000 + k, "success": s, "max_reward": r}
            for k, (s, r) in enumerate(zip(successes, max_rewards, strict=True))
        ]
    }


def test_compare_joins_by_seed():
    ours = _eps([True, True, False, False], [1.0, 1.0, 0.5, 0.2])
    theirs = _eps([True, False, True, False], [1.0, 0.8, 1.0, 0.2])
    theirs["per_episode"].reverse()  # order must not matter
    out = crosscheck.compare(ours, theirs)
    assert (out["success_both"], out["success_ours_only"], out["success_lerobot_only"]) == (1, 1, 1)
    assert out["per_episode_agreement"] == 0.5
    assert out["disagreeing_seeds"] == [1001, 1002]
    assert out["ours"]["successes"] == out["lerobot_eval"]["successes"] == 2
    assert out["intervals_overlap"]
    assert out["mean_abs_max_reward_diff"] == pytest.approx((0.2 + 0.5) / 4)


def test_compare_refuses_different_seeds():
    with pytest.raises(ValueError, match="different seeds"):
        crosscheck.compare(_eps([True], [1.0]), {"per_episode": [{"seed": 2000, "success": True, "max_reward": 1.0}]})


def test_start_states_match_lerobot_eval():
    """Our 50 test episodes start exactly where `lerobot-eval --seed=1000` starts them."""
    pytest.importorskip("lerobot.envs.factory")
    assert crosscheck.start_states() == 0.0
