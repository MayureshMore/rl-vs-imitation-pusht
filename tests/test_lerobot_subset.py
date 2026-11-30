"""Regression test for the LeRobot 0.4.4 demo-subset bug fixed in pushtbench.lerobot_train (ZP-2).

With `--dataset.episodes=[...]`, LeRobotDataset loads only those episodes' frames, but
EpisodeAwareSampler yields frame indices of the full dataset. SubsetAwareSampler maps them through
the dataset's `_absolute_to_relative_idx`. The fake dataset below has the same shape as the real
one (episode start/end indices and that map), so the test needs no download and runs in CI.
"""

import pytest
from lerobot.datasets.sampler import EpisodeAwareSampler

import pushtbench.lerobot_train as fix

EP_LEN = 10
N_EPISODES = 6
FROM = [i * EP_LEN for i in range(N_EPISODES)]
TO = [(i + 1) * EP_LEN for i in range(N_EPISODES)]
DROP_LAST = 2  # Diffusion Policy sets drop_n_last_frames, which is what selects this sampler


class FakeSubsetDataset:
    """The parts of LeRobotDataset that the sampler fix reads."""

    def __init__(self, episodes):
        self.episodes = episodes
        if episodes is None:
            self._absolute_to_relative_idx = None
            self._len = TO[-1]
        else:
            # LeRobot builds the map the same way: enumerate the kept frames' absolute indices.
            kept = [i for ep in episodes for i in range(FROM[ep], TO[ep])]
            self._absolute_to_relative_idx = {a: r for r, a in enumerate(kept)}
            self._len = len(kept)

    def __len__(self):
        return self._len


def make_sampler(cls, ds, shuffle=True):
    # Same arguments as lerobot_train.py builds it with in 0.4.4.
    return cls(FROM, TO, episode_indices_to_use=ds.episodes, drop_n_last_frames=DROP_LAST, shuffle=shuffle)


@pytest.fixture
def use_dataset(monkeypatch):
    def _use(ds):
        monkeypatch.setitem(fix._LATEST, "dataset", ds)
        return ds

    return _use


@pytest.mark.parametrize("episodes", [[0], [1, 4], [5, 2, 3]])
def test_every_index_is_in_range_for_a_subset(use_dataset, episodes):
    ds = use_dataset(FakeSubsetDataset(episodes))
    sampler = make_sampler(fix.SubsetAwareSampler, ds)
    drawn = list(sampler)
    assert len(drawn) == len(sampler) == len(episodes) * (EP_LEN - DROP_LAST)
    assert all(0 <= i < len(ds) for i in drawn)
    assert len(set(drawn)) == len(drawn)


def test_subset_keeps_the_same_frames_relabelled(use_dataset):
    ds = use_dataset(FakeSubsetDataset([1, 4]))
    fixed = make_sampler(fix.SubsetAwareSampler, ds, shuffle=False)
    raw = make_sampler(EpisodeAwareSampler, ds, shuffle=False)
    # Same frames, in the same order, only translated to the loaded dataset's positions; the last
    # DROP_LAST frames of each episode are still dropped.
    assert list(fixed) == [ds._absolute_to_relative_idx[i] for i in raw]
    assert list(fixed) == list(range(0, 8)) + list(range(10, 18))


def test_unpatched_sampler_goes_out_of_range(use_dataset):
    # The bug itself, on LeRobot 0.4.4. If this starts failing after a LeRobot upgrade, the
    # upstream sampler handles subsets itself (it does from v0.6.0) and the patch can go.
    ds = use_dataset(FakeSubsetDataset([1, 4]))
    assert max(make_sampler(EpisodeAwareSampler, ds)) >= len(ds)


def test_all_episodes_leaves_the_sampler_unchanged(use_dataset):
    ds = use_dataset(FakeSubsetDataset(None))
    fixed = make_sampler(fix.SubsetAwareSampler, ds, shuffle=False)
    raw = make_sampler(EpisodeAwareSampler, ds, shuffle=False)
    assert fixed.indices == raw.indices


def test_patch_swaps_the_sampler_and_remembers_the_dataset(monkeypatch):
    monkeypatch.setattr(fix.lt, "EpisodeAwareSampler", EpisodeAwareSampler)
    monkeypatch.setattr(fix.lt, "make_dataset", fix._make_dataset)
    ds = FakeSubsetDataset([3])
    monkeypatch.setattr(fix, "_make_dataset", lambda cfg: ds)
    monkeypatch.setitem(fix._LATEST, "dataset", None)

    fix.patch()

    assert fix.lt.EpisodeAwareSampler is fix.SubsetAwareSampler
    assert fix.lt.make_dataset(cfg=None) is ds
    assert fix._LATEST["dataset"] is ds
