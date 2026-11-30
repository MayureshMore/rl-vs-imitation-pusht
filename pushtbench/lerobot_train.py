"""`lerobot-train` (LeRobot 0.4.4) with a fix for training on a subset of episodes.

    python -m pushtbench.lerobot_train <the same arguments as lerobot-train>

The bug: with `--dataset.episodes=[...]`, LeRobotDataset loads only those episodes' frames, but
policies that set `drop_n_last_frames` (Diffusion Policy does) are fed by `EpisodeAwareSampler`,
which yields frame indices of the *full* dataset. Training on 21 of 206 Push-T demos then fails
with `IndexError: Invalid key: 15714 is out of bounds for size 2436`.

The fix: translate the sampler's indices through the dataset's own `_absolute_to_relative_idx`
map, which LeRobot already builds for exactly this purpose but doesn't apply here. Nothing else in
the training loop changes, and with all episodes the map is None and the sampler is untouched.
"""

from __future__ import annotations

import lerobot.scripts.lerobot_train as lt
from lerobot.datasets.sampler import EpisodeAwareSampler

_LATEST = {}
_make_dataset = lt.make_dataset


def _make_dataset_and_remember(cfg):
    ds = _make_dataset(cfg)
    _LATEST["dataset"] = ds
    return ds


class SubsetAwareSampler(EpisodeAwareSampler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mapping = getattr(_LATEST.get("dataset"), "_absolute_to_relative_idx", None)
        if mapping is not None:
            self.indices = [mapping[i] for i in self.indices]


def patch() -> None:
    lt.make_dataset = _make_dataset_and_remember
    lt.EpisodeAwareSampler = SubsetAwareSampler


def main() -> None:
    patch()
    lt.main()


if __name__ == "__main__":
    main()
