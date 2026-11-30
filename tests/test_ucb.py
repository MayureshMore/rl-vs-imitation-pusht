import math

import numpy as np
import pytest

from pushtbench.ucb import UCB1


def test_tries_every_arm_once_in_order():
    b = UCB1(4)
    for expected in range(4):
        arm = b.select()
        assert arm == expected
        b.update(arm, 0.1)
    assert b.counts == [1, 1, 1, 1]


def test_score_is_value_plus_bonus():
    b = UCB1(2, c=1.0, value="mean")
    b.update(0, 0.2)
    b.update(1, 0.6)
    b.update(1, 0.4)
    t = 3
    assert b.scores()[0] == pytest.approx(0.2 + math.sqrt(2 * math.log(t) / 1))
    assert b.scores()[1] == pytest.approx(0.5 + math.sqrt(2 * math.log(t) / 2))


def test_last_vs_mean_value():
    for value, expected in [("last", 0.9), ("mean", 0.5)]:
        b = UCB1(1, value=value)
        b.update(0, 0.1)
        b.update(0, 0.9)
        assert b.estimate(0) == pytest.approx(expected)


def test_rejects_rewards_outside_unit_interval():
    with pytest.raises(ValueError):
        UCB1(2).update(0, 1.5)


def test_state_round_trip():
    b = UCB1(3, c=0.2)
    for a, r in [(0, 0.1), (1, 0.5), (2, 0.3)]:
        b.update(a, r)
    b2 = UCB1.from_state_dict(b.state_dict())
    assert b2.select() == b.select()
    assert b2.scores() == b.scores()


def simulate(c: float, ceilings=(0.4, 0.5, 0.6, 0.7), n_pulls: int = 20, seed: int = 0) -> list[int]:
    """Four arms whose scores rise towards different ceilings as they train, plus eval noise."""
    rng = np.random.default_rng(seed)
    pulls = [0] * len(ceilings)
    b = UCB1(len(ceilings), c=c, value="last")
    for _ in range(n_pulls):
        a = b.select()
        pulls[a] += 1
        score = ceilings[a] * (1 - math.exp(-0.4 * pulls[a])) + rng.normal(0, 0.03)
        b.update(a, float(np.clip(score, 0, 1)))
    return pulls


def test_configured_c_favours_the_best_arm_without_starving_it():
    import yaml

    from pushtbench.results import REPO_ROOT

    c = yaml.safe_load((REPO_ROOT / "configs" / "ucb.yaml").read_text())["ucb"]["c"]
    for seed in range(20):
        pulls = simulate(c=c, seed=seed)
        assert pulls[3] >= 8, (seed, pulls)  # an even split would give it 5
        assert min(pulls) >= 1


def test_textbook_c_is_close_to_an_even_split_at_this_budget():
    # Why the config lowers c: with c=1 the bonus swamps 0.1 score gaps within 20 pulls.
    for seed in range(20):
        assert simulate(c=1.0, seed=seed)[3] <= 7


def test_small_c_can_lock_onto_a_worse_arm():
    # And why it doesn't go lower: c=0.2 sometimes stops trying the best arm after one pull.
    assert min(simulate(c=0.2, seed=s)[3] for s in range(20)) <= 2
