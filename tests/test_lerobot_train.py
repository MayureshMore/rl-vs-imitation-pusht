"""Regression test for the demo-subset fix in pushtbench/lerobot_train.py (ZP-2, #10).

LeRobot 0.4.4's EpisodeAwareSampler yields frame indices of the full dataset, but with
`--dataset.episodes=[...]` the dataset only holds the chosen episodes' frames. Training Diffusion
Policy on 21 of 206 demos crashed with `IndexError: Invalid key: 15714 is out of bounds for
size 2436`. These tests rebuild that situation with a small fake dataset (no download), so CI
catches it if the fix stops applying, for example after a LeRobot upgrade renames what we patch.
"""

import inspect
from types import SimpleNamespace

import pytest

lt = pytest.importorskip("lerobot.scripts.lerobot_train")
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.sampler import EpisodeAwareSampler

from pushtbench import lerobot_train

# 8 episodes of different lengths laid out back to back, as in a LeRobot dataset.
LENGTHS = [12, 30, 9, 25, 40, 11, 18, 22]
FROM = [sum(LENGTHS[:i]) for i in range(len(LENGTHS))]
TO = [f + n for f, n in zip(FROM, LENGTHS, strict=True)]
SUBSET = [1, 4, 6]
DROP_LAST = 7  # Diffusion Policy drops the last frames of each episode (horizon - n_action_steps + 1)


def fake_subset_dataset(episodes):
    """What LeRobotDataset 0.4.4 holds when only `episodes` are loaded: their frames, in order,
    plus `_absolute_to_relative_idx` (absolute frame index -> position in the loaded frames)."""
    if episodes is None:
        return SimpleNamespace(_absolute_to_relative_idx=None, n_frames=TO[-1])
    absolute = [i for ep in episodes for i in range(FROM[ep], TO[ep])]
    return SimpleNamespace(_absolute_to_relative_idx={a: r for r, a in enumerate(absolute)}, n_frames=len(absolute))


@pytest.fixture
def remembered(monkeypatch):
    """Point the patched sampler at a given fake dataset, as `make_dataset` would."""
    monkeypatch.setattr(lerobot_train, "_LATEST", {})

    def remember(ds):
        lerobot_train._LATEST["dataset"] = ds
        return ds

    return remember


def make_sampler(cls, episodes, shuffle=False):
    return cls(FROM, TO, episode_indices_to_use=episodes, drop_n_last_frames=DROP_LAST, shuffle=shuffle)


def test_pinned_lerobot_still_has_the_bug():
    """Without the fix, a subset gets indices past the end of the loaded frames.

    If this starts failing, the installed LeRobot no longer has the bug (fixed upstream in v0.6.0,
    huggingface/lerobot#3824) and the patch can be dropped when we upgrade.
    """
    ds = fake_subset_dataset(SUBSET)
    assert max(make_sampler(EpisodeAwareSampler, SUBSET).indices) >= ds.n_frames


@pytest.mark.parametrize("shuffle", [False, True])
def test_subset_indices_are_in_range(remembered, shuffle):
    ds = remembered(fake_subset_dataset(SUBSET))
    sampler = make_sampler(lerobot_train.SubsetAwareSampler, SUBSET, shuffle=shuffle)
    got = list(sampler)
    assert len(got) == len(sampler) == sum(LENGTHS[ep] - DROP_LAST for ep in SUBSET)
    assert all(0 <= i < ds.n_frames for i in got)


def test_subset_indices_point_at_the_same_frames(remembered):
    """Each mapped index is the same frame the unpatched sampler meant, so the last frames of each
    episode are still dropped and no frame of another episode leaks in."""
    ds = remembered(fake_subset_dataset(SUBSET))
    absolute = make_sampler(EpisodeAwareSampler, SUBSET).indices
    relative = make_sampler(lerobot_train.SubsetAwareSampler, SUBSET).indices
    inverse = {r: a for a, r in ds._absolute_to_relative_idx.items()}
    assert [inverse[r] for r in relative] == absolute


def test_all_episodes_leaves_the_sampler_unchanged(remembered):
    remembered(fake_subset_dataset(None))
    unpatched = make_sampler(EpisodeAwareSampler, None).indices
    assert make_sampler(lerobot_train.SubsetAwareSampler, None).indices == unpatched


def test_patch_hooks_into_lerobot_train(monkeypatch, remembered):
    """The names the fix replaces still exist in lerobot-train, and patch() swaps both."""
    assert hasattr(lt, "make_dataset") and lt.EpisodeAwareSampler is EpisodeAwareSampler
    # patch() replaces these module attributes; monkeypatch puts them back after the test
    for name in ("make_dataset", "EpisodeAwareSampler", "save_checkpoint"):
        monkeypatch.setattr(lt, name, getattr(lt, name))
    lerobot_train.patch()
    assert lt.EpisodeAwareSampler is lerobot_train.SubsetAwareSampler
    assert lt.make_dataset is lerobot_train._make_dataset_and_remember


def test_patched_make_dataset_remembers_the_dataset(monkeypatch, remembered):
    """The sampler reads the map from the dataset that make_dataset returned last."""
    ds = fake_subset_dataset(SUBSET)
    monkeypatch.setattr(lerobot_train, "_make_dataset", lambda cfg: ds)
    assert lerobot_train._make_dataset_and_remember(cfg=None) is ds
    assert lerobot_train._LATEST["dataset"] is ds


def test_lerobot_dataset_builds_the_index_map():
    """The fix relies on this private attribute; fail loudly if LeRobot renames it."""
    assert "_absolute_to_relative_idx" in inspect.getsource(LeRobotDataset)
