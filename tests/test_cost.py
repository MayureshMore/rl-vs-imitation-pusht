import importlib.util
import os
import sys
from pathlib import Path

import pytest

from pushtbench.results import REPO_ROOT, append_eval_row


@pytest.fixture
def plot_results(monkeypatch, tmp_path):
    monkeypatch.setenv("PUSHTBENCH_PLOTS", str(tmp_path / "plots"))
    spec = importlib.util.spec_from_file_location("plot_results", REPO_ROOT / "scripts" / "plot_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RATES = {"currency": "USD", "per_hour": {"cpu": 0.5, "cuda": None}}


def test_hardware_class(plot_results):
    assert plot_results.hardware_class("cpu:Apple M3 Max") == "cpu"
    assert plot_results.hardware_class("cuda:Tesla T4") == "cuda"
    assert plot_results.hardware_class("mps") == "mps"
    assert plot_results.hardware_class(float("nan")) == ""


def test_cost_uses_the_rate_or_says_todo(plot_results):
    assert plot_results.fmt_cost(2.0, "cpu:Apple M3 Max", RATES) == "1.00 USD"
    assert plot_results.fmt_cost(2.0, "cuda:Tesla T4", RATES) == "TODO(rate)"
    assert plot_results.fmt_cost(float("nan"), "cpu:x", RATES) == "–"


def test_committed_rates_file_has_every_hardware_class(plot_results):
    rates = plot_results.load_rates()
    assert rates["currency"] == "USD" and {"cpu", "cuda", "mps"} <= set(rates["per_hour"])


def test_summary_shows_hours_and_cost(plot_results, monkeypatch):
    for seed, hours in ((0, 2.0), (1, 4.0)):
        append_eval_row(
            {
                "run_id": f"sac_s{seed}",
                "method": "sac",
                "family": "rl",
                "seed": seed,
                "obs": "keypoints",
                "env_steps": 1000,
                "train_hours": hours,
                "device": "cpu:Apple M3 Max",
                "n_episodes": 50,
                "success_rate": 0.5,
            }
        )
    append_eval_row(
        {
            "run_id": "diffusion_keypoints_f1.00_s0",
            "method": "diffusion_keypoints",
            "family": "il",
            "seed": 0,
            "obs": "keypoints",
            "n_demos": 206,
            "train_steps": 100,
            "train_hours": 1.5,
            "device": "cuda:Tesla T4",
            "n_episodes": 50,
            "success_rate": 0.6,
        }
    )
    monkeypatch.setattr(plot_results, "load_rates", lambda: RATES)
    monkeypatch.setattr(sys, "argv", ["plot_results.py"])
    plot_results.main()
    summary = (Path(os.environ["PUSHTBENCH_RESULTS"]) / "SUMMARY.md").read_text()
    assert "| Train hours / run | Train hours (all runs) | Hardware | Cost / run |" in summary
    sac = next(line for line in summary.splitlines() if line.startswith("| sac |"))
    assert "| 3.00 | 6.00 | cpu:Apple M3 Max | 1.50 USD |" in sac
    assert "| cpu | 2 | 6.00 | 0.50 USD | 3.00 USD |" in summary
    assert "| cuda | 1 | 1.50 | TODO(rate) | TODO(rate) |" in summary


def test_cost_per_run_prices_each_run_by_its_own_hardware(plot_results):
    import pandas as pd

    rates = {"currency": "USD", "per_hour": {"cpu": 0.5, "cuda": 2.0}}
    g = pd.DataFrame({"train_hours": [2.0, 1.0], "device": ["cpu:Apple M3 Max", "cuda:Tesla T4"]})
    assert plot_results.fmt_cost_per_run(g, rates) == "1.50 USD"  # (2 * 0.5 + 1 * 2.0) / 2
    assert plot_results.fmt_cost_per_run(g, RATES) == "TODO(rate)"  # cuda has no rate there
