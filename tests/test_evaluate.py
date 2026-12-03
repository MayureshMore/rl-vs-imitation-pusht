import csv
import os
import platform
import sys
import types
from pathlib import Path

import pytest

from pushtbench.evaluate import TEST_SEED_START, evaluate_and_log, run_episodes
from pushtbench.policies import RandomPolicy
from pushtbench.results import (
    EVAL_COLUMNS,
    REPO_ROOT,
    append_eval_row,
    cpu_model,
    device_name,
    rel,
    wilson_interval,
    write_json,
)


def test_same_seeds_same_results():
    a = run_episodes(RandomPolicy(seed=0), n_episodes=3)
    b = run_episodes(RandomPolicy(seed=0), n_episodes=3)
    assert a["per_episode"] == b["per_episode"]
    assert [e["seed"] for e in a["per_episode"]] == [TEST_SEED_START, TEST_SEED_START + 1, TEST_SEED_START + 2]


def test_metrics_are_consistent():
    res = run_episodes(RandomPolicy(seed=1), n_episodes=4)
    eps = res["per_episode"]
    assert res["success_rate"] == sum(e["success"] for e in eps) / 4
    assert all(1 <= e["length"] <= 300 for e in eps)
    assert all(0 <= e["max_reward"] <= 1 for e in eps)
    assert res["success_ci_low"] <= res["success_rate"] <= res["success_ci_high"]


def test_wilson_interval():
    lo, hi = wilson_interval(0, 50)
    assert lo == 0 and 0.05 < hi < 0.08
    lo, hi = wilson_interval(33, 50)  # ~65%: the pretrained model's reported rate
    assert 0.51 < lo < 0.54 and 0.77 < hi < 0.80


def test_evaluate_and_log_writes_one_row(isolated_results):
    meta = {"run_id": "t", "method": "random", "family": "baseline", "obs": "keypoints"}
    evaluate_and_log(RandomPolicy(), meta, n_episodes=2)
    path = Path(os.environ["PUSHTBENCH_RESULTS"]) / "evals.csv"
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 1 and rows[0]["method"] == "random" and rows[0]["n_episodes"] == "2"
    assert list(rows[0]) == EVAL_COLUMNS


def test_unknown_columns_are_rejected():
    with pytest.raises(KeyError):
        append_eval_row({"not_a_column": 1})


def test_gifs_written(isolated_results, tmp_path):
    res = run_episodes(RandomPolicy(), n_episodes=1, gif_prefix="random", gif_dir=tmp_path / "gifs")
    assert len(res["gifs"]) == 1
    ((kind, info),) = res["gifs"].items()
    assert (tmp_path / "gifs" / f"random_{kind}.gif").stat().st_size > 1000


def test_write_json_ends_with_newline(tmp_path):
    # pre-commit's end-of-file-fixer fails CI on committed results JSON without one
    path = tmp_path / "x.json"
    write_json({"a": 1}, path)
    assert path.read_text().endswith("}\n")


def test_rel_is_repo_relative_with_forward_slashes():
    assert rel(REPO_ROOT / "outputs" / "sac_s0" / "final.zip") == "outputs/sac_s0/final.zip"


def test_checkpoint_without_norm_stats_is_refused():
    """A migrated checkpoint without its stats outputs (1, 1) px and would silently score 0%."""
    pytest.importorskip("lerobot")
    from types import SimpleNamespace

    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature

    from pushtbench.policies import check_norm_stats

    feats = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    norm = {FeatureType.ACTION: NormalizationMode.MIN_MAX}
    with_stats = SimpleNamespace(features=feats, norm_map=norm, _tensor_stats={"action": {"min": 0, "max": 1}})
    without = SimpleNamespace(features=feats, norm_map=norm, _tensor_stats={})
    identity = SimpleNamespace(
        features=feats, norm_map={FeatureType.ACTION: NormalizationMode.IDENTITY}, _tensor_stats={}
    )
    check_norm_stats(SimpleNamespace(steps=[with_stats, identity]))
    with pytest.raises(ValueError, match="no normalization stats"):
        check_norm_stats(SimpleNamespace(steps=[without]), path="x")


def test_cpu_device_names_the_chip():
    name = device_name("cpu")
    assert name.startswith("cpu:") and name not in ("cpu:", "cpu:arm", "cpu:arm64", "cpu:x86_64")


def test_cpu_model_reads_the_windows_registry(monkeypatch):
    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE=0,
        OpenKey=lambda root, sub: Key(),
        QueryValueEx=lambda key, name: ("Intel(R) Core(TM) i7-12700H  " if name == "ProcessorNameString" else None, 1),
    )
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert cpu_model() == "Intel(R) Core(TM) i7-12700H"
