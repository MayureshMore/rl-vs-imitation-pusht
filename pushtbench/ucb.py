"""UCB1 allocation of a training budget across arms (here: reward-shaping variants).

My SDN paper used LinUCB, which scores each arm as (estimated value + exploration bonus)
given a context vector. Choosing between reward-shaping variants has no context, so this
is plain UCB1, the context-free version of the same rule:

    score_i = value_i + c * sqrt(2 * ln(t) / n_i)

t is the total number of pulls so far and n_i is how often arm i was pulled. Every arm is
pulled once before the rule kicks in.

One pull = train that arm's own learner for one chunk of environment steps, then evaluate
it. The reward of a pull is a score in [0, 1] from the shared evaluator.

Training curves rise over time, so the classic running mean undervalues an arm that starts
slowly and then improves. `value="last"` uses the most recent score instead, which tracks a
learning curve better. `value="mean"` gives textbook UCB1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class UCB1:
    n_arms: int
    c: float = 1.0
    value: str = "last"  # "last" or "mean"
    counts: list[int] = field(default_factory=list)
    sums: list[float] = field(default_factory=list)
    last: list[float] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.value not in ("last", "mean"):
            raise ValueError(f"value must be 'last' or 'mean', got {self.value!r}")
        if self.n_arms < 1:
            raise ValueError("need at least one arm")
        self.counts = self.counts or [0] * self.n_arms
        self.sums = self.sums or [0.0] * self.n_arms
        self.last = self.last or [0.0] * self.n_arms

    @property
    def t(self) -> int:
        return sum(self.counts)

    def estimate(self, arm: int) -> float:
        if self.counts[arm] == 0:
            return 0.0
        if self.value == "mean":
            return self.sums[arm] / self.counts[arm]
        return self.last[arm]

    def bonus(self, arm: int) -> float:
        if self.counts[arm] == 0:
            return math.inf
        return self.c * math.sqrt(2.0 * math.log(max(self.t, 1)) / self.counts[arm])

    def scores(self) -> list[float]:
        return [self.estimate(a) + self.bonus(a) for a in range(self.n_arms)]

    def select(self) -> int:
        """Return the arm to pull next. Untried arms go first, in index order."""
        for a in range(self.n_arms):
            if self.counts[a] == 0:
                return a
        scores = self.scores()
        best = max(scores)
        # Ties go to the lowest index so runs are reproducible.
        return scores.index(best)

    def update(self, arm: int, reward: float) -> None:
        if not 0.0 <= reward <= 1.0:
            raise ValueError(f"reward must be in [0, 1], got {reward}")
        scores_before = self.scores()
        self.counts[arm] += 1
        self.sums[arm] += reward
        self.last[arm] = reward
        self.history.append(
            {
                "pull": self.t,
                "arm": arm,
                "reward": reward,
                "scores_before": scores_before,
                "counts": list(self.counts),
            }
        )

    def state_dict(self) -> dict:
        return {
            "n_arms": self.n_arms,
            "c": self.c,
            "value": self.value,
            "counts": list(self.counts),
            "sums": list(self.sums),
            "last": list(self.last),
            "history": list(self.history),
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "UCB1":
        return cls(**d)
