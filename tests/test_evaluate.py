import csv
import os
from pathlib import Path

import pytest

from pushtbench.evaluate import TEST_SEED_START, evaluate_and_log, run_episodes
from pushtbench.policies import RandomPolicy
from pushtbench.results import EVAL_COLUMNS, REPO_ROOT, append_eval_row, rel, wilson_interval, write_json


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
    path = Path(os.environ["PUSHTBENCH_RESULTS"]) / "evals" / "t.csv"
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


def test_row_without_run_id_is_refused():
    with pytest.raises(ValueError, match="run_id"):
        append_eval_row({"method": "random"})


def test_old_single_file_is_warned_about(isolated_results):
    from pushtbench.results import load_evals

    old = Path(os.environ["PUSHTBENCH_RESULTS"]) / "evals.csv"
    old.parent.mkdir(parents=True)
    old.write_text("run_id\nsac_s0\n")
    with pytest.warns(UserWarning, match="old single-file layout"):
        load_evals()
