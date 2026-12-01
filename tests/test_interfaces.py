"""Pins the interfaces between the workstreams (docs/plan.md section 2).

A failure here means an interface changed. That needs a PR reviewed by every workstream that
uses it, and docs/plan.md section 2 updated in the same PR.
"""

import csv
import dataclasses
import inspect
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from pushtbench.demos import SUBSETS_PATH, DemoTransitions, episodes_for_frac, make_subsets
from pushtbench.envs import (
    MAX_EPISODE_STEPS,
    action_from_unit,
    action_to_unit,
    keypoint_obs_to_vec,
    make_raw_env,
    make_rl_env,
)
from pushtbench.evaluate import TEST_SEED_START, VAL_SEED_START, detail_tag, evaluate_and_log, run_episodes
from pushtbench.policies import BCPolicy, LeRobotPolicy, RandomPolicy, SB3Policy
from pushtbench.results import EVAL_COLUMNS, REPO_ROOT, append_eval_row, load_evals
from pushtbench.run_ucb import UCB_COLUMNS
from pushtbench.train_rl import default_run_id

RUN_ID_RE = re.compile(r"^[a-z][a-z0-9_]*?(_f\d\.\d\d)?_s\d+$")


# 2.1 Observation and action space (owner MM) ------------------------------------------------


def test_obs_vector_formula():
    kp, agent = np.arange(16, dtype=np.float64) * 32, np.array([0.0, 512.0])
    vec = keypoint_obs_to_vec(kp, agent)
    assert vec.dtype == np.float32 and vec.shape == (18,)
    assert np.allclose(vec, np.concatenate([kp, agent]) / 256 - 1)  # keypoints first, then the agent


def test_action_scaling_and_clipping():
    assert np.allclose(action_to_unit(np.array([0.0, 256.0])), [-1.0, 0.0])
    a = action_from_unit(np.array([-5.0, 5.0]))
    assert a.dtype == np.float32 and np.allclose(a, [0.0, 512.0])


@pytest.mark.parametrize(
    "obs, keys",
    [
        ("keypoints", {"environment_state": (16,), "agent_pos": (2,)}),
        ("pixels", {"pixels": (96, 96, 3), "agent_pos": (2,)}),
    ],
)
def test_raw_env_observations(obs, keys):
    o, _ = make_raw_env(obs).reset(seed=TEST_SEED_START)
    assert {k: v.shape for k, v in o.items()} == keys


def test_raw_env_ends_after_300_steps():
    assert MAX_EPISODE_STEPS == 300
    env = make_raw_env("keypoints")
    env.reset(seed=TEST_SEED_START)
    steps, trunc = 0, False
    while not trunc and steps < 400:
        _, _, term, trunc, _ = env.step(np.array([20.0, 20.0]))  # park in a corner: never succeeds
        assert not term
        steps += 1
    assert steps == 300


def test_rl_env_monitor_records_env_reward_under_shaping():
    env = make_rl_env(shaping="reach_goal")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    env_return = 0.0
    while True:
        _, _, term, trunc, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        env_return += info["env_reward"]
        if term or trunc:
            break
    assert info["episode"]["r"] == pytest.approx(env_return, abs=1e-5)


# 2.2 Demos (owner ZP) -------------------------------------------------------------------------


def test_demo_subsets_file_schema():
    d = json.loads(SUBSETS_PATH.read_text())
    assert set(d) == {"dataset", "seed", "counts", "subsets"}
    assert d["counts"] == {k: len(v) for k, v in d["subsets"].items()}
    assert d["subsets"] == make_subsets(seed=d["seed"])  # the committed file is the seeded draw
    assert episodes_for_frac(0.1) == d["subsets"]["0.10"]
    with pytest.raises(KeyError):
        episodes_for_frac(0.3)


def test_demo_transition_fields():
    names = [f.name for f in dataclasses.fields(DemoTransitions)]
    assert names == ["obs", "actions", "next_obs", "rewards", "dones", "episode_index", "n_episodes"]


# 2.3 Policy adapter (owner SP) ----------------------------------------------------------------


def _sb3_policy():
    from stable_baselines3 import SAC

    return SAC("MlpPolicy", make_rl_env(monitor=False), buffer_size=100, device="cpu", seed=0)


def _bc_policy():
    import torch

    from pushtbench.bc import BCNet

    torch.manual_seed(0)
    return BCPolicy(net=BCNet())


@pytest.mark.parametrize(
    "make",
    [lambda: RandomPolicy(seed=0), lambda: SB3Policy(model=_sb3_policy()), _bc_policy],
    ids=["random", "sb3", "bc"],
)
def test_policy_adapters_follow_the_protocol(make):
    policy = make()
    assert policy.obs in ("keypoints", "pixels")
    env = make_raw_env(policy.obs)
    raw, _ = env.reset(seed=TEST_SEED_START)
    assert policy.reset() is None
    for _ in range(3):
        a = policy.act(raw)
        assert isinstance(a, np.ndarray) and a.dtype == np.float32 and a.shape == (2,)
        assert np.all((a >= 0) & (a <= 512))
        raw, *_ = env.step(a)


@pytest.mark.parametrize("cls", [RandomPolicy, SB3Policy, BCPolicy, LeRobotPolicy])
def test_adapter_methods(cls):
    # LeRobotPolicy needs a checkpoint, so CI only checks its shape; it sets ``obs`` from the checkpoint.
    assert list(inspect.signature(cls.act).parameters) == ["self", "raw_obs"]
    assert list(inspect.signature(cls.reset).parameters) == ["self"]


# 2.4 Evaluation call (owner SP) ---------------------------------------------------------------


def test_protocol_constants():
    assert (TEST_SEED_START, VAL_SEED_START) == (1000, 5000)


def test_run_episodes_result_keys():
    res = run_episodes(RandomPolicy(), n_episodes=1)
    assert {
        "n_episodes",
        "seed_start",
        "success_rate",
        "success_ci_low",
        "success_ci_high",
        "avg_sum_reward",
        "avg_max_reward",
        "avg_ep_len",
        "per_episode",
        "gifs",
    } <= set(res)
    assert {"seed", "success", "sum_reward", "max_reward", "length"} <= set(res["per_episode"][0])


@pytest.mark.parametrize(
    "meta, tag",
    [
        ({"run_id": "sac_s0", "env_steps": 0}, "sac_s0__0"),  # first RL eval
        ({"run_id": "sac_s0", "env_steps": 50000}, "sac_s0__50000"),
        ({"run_id": "act_f1.00_s0", "env_steps": 0, "train_steps": 25000}, "act_f1.00_s0__25000"),  # IL
        ({"run_id": "random"}, "random__final"),
    ],
)
def test_eval_detail_names(meta, tag):
    assert detail_tag(meta) == tag


def test_evaluate_and_log_writes_detail_json(isolated_results):
    meta = {"run_id": "random_s0", "method": "random", "family": "baseline", "obs": "keypoints", "env_steps": 0}
    evaluate_and_log(RandomPolicy(), meta, n_episodes=1)
    detail = json.loads((Path(os.environ["PUSHTBENCH_RESULTS"]) / "eval_details" / "random_s0__0.json").read_text())
    assert detail["meta"] == meta and len(detail["per_episode"]) == 1


def test_evaluate_and_log_rejects_unknown_meta():
    with pytest.raises(KeyError):
        evaluate_and_log(RandomPolicy(), {"run_id": "x", "not_a_column": 1}, n_episodes=1)


# 2.5 Result files (owner SP; columns are append-only) -----------------------------------------

FROZEN_EVAL_COLUMNS = [
    "timestamp",
    "run_id",
    "method",
    "family",
    "seed",
    "obs",
    "n_demos",
    "demo_frac",
    "env_steps",
    "train_steps",
    "train_hours",
    "device",
    "n_episodes",
    "success_rate",
    "success_ci_low",
    "success_ci_high",
    "avg_sum_reward",
    "avg_max_reward",
    "avg_ep_len",
    "eval_seed_start",
    "checkpoint",
    "git_commit",
    "notes",
]


def test_evals_csv_columns_are_append_only():
    assert EVAL_COLUMNS[: len(FROZEN_EVAL_COLUMNS)] == FROZEN_EVAL_COLUMNS
    assert EVAL_COLUMNS[len(FROZEN_EVAL_COLUMNS) :][:4] == [  # SP-2 provenance, #16
        "config_path",
        "dataset_repo",
        "dataset_revision",
        "wandb_run_id",
    ]
    assert len(set(EVAL_COLUMNS)) == len(EVAL_COLUMNS)


def test_one_results_file_per_run(isolated_results):
    """SP-7 (#26): each run appends only to results/evals/<run_id>.csv, so two branches that add
    different runs never conflict; load_evals() reads them back as one table in time order."""
    append_eval_row({"timestamp": "2026-01-02T00:00:00", "run_id": "sac_s0", "env_steps": 50000})
    append_eval_row({"timestamp": "2026-01-01T00:00:00", "run_id": "bc_f0.10_s0", "train_steps": 20000})
    append_eval_row({"timestamp": "2026-01-03T00:00:00", "run_id": "sac_s0", "env_steps": 100000})
    res = Path(os.environ["PUSHTBENCH_RESULTS"])
    assert sorted(p.name for p in (res / "evals").iterdir()) == ["bc_f0.10_s0.csv", "sac_s0.csv"]
    df = load_evals(dtype=str)
    assert list(df.columns) == EVAL_COLUMNS
    assert list(df["run_id"]) == ["bc_f0.10_s0", "sac_s0", "sac_s0"]
    assert list(df["env_steps"].fillna("")) == ["", "50000", "100000"]


def test_il_runs_header():
    script = (REPO_ROOT / "scripts" / "train_il.sh").read_text()
    header = "timestamp,run_id,policy,dataset,demo_frac,n_demos,steps,batch_size,seed,device,session_hours,output_dir"
    assert f'echo "{header}"' in script
    row = re.search(r'^echo "\$\(date [^)]*\),(.*)" >> "\$RES/il_runs.csv"$', script, re.M)
    assert row and len(row.group(1).split(",")) == len(header.split(",")) - 1  # one value per column after timestamp


def test_ucb_log_columns():
    assert UCB_COLUMNS == [
        "timestamp",
        "mode",
        "seed",
        "pull",
        "arm",
        "arm_steps",
        "total_steps",
        "val_success_rate",
        "val_avg_max_reward",
        "score",
        "ucb_scores",
        "counts",
        "train_hours_total",
    ]


# 2.6 Names and locations ------------------------------------------------------------------------


def test_run_ids():
    assert default_run_id("sac", 0) == "sac_s0"
    assert default_run_id("hybrid_bc_sac", 2, 0.1) == "hybrid_bc_sac_f0.10_s2"
    for rid in ("sac_s0", "ppo_s2", "hybrid_bc_sac_f0.10_s2", "diffusion_keypoints_f0.25_s0"):
        assert RUN_ID_RE.match(rid), rid
    script = (REPO_ROOT / "scripts" / "train_il.sh").read_text()
    assert 'RUN_ID="${POLICY}_f${FRAC_FMT}_s${SEED}"' in script
    assert 'OUT="${PUSHTBENCH_OUTPUTS:-outputs}/il/$RUN_ID"' in script


def test_train_rl_writes_checkpoints_and_rows(isolated_results):
    """A 300-step SAC run (no gradient updates yet) checks names and files end to end."""
    from pushtbench.train_rl import main

    main(["--algo", "sac", "--total-steps", "300", "--eval-every", "150", "--eval-episodes", "1", "--threads", "1"])
    out = Path(os.environ["PUSHTBENCH_OUTPUTS"]) / "sac_s0"
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == [
        "step_000000000.zip",
        "step_000000150.zip",
        "step_000000300.zip",
    ]
    assert (out / "final.zip").is_file() and (out / "run.json").is_file()
    res = Path(os.environ["PUSHTBENCH_RESULTS"])
    assert [p.name for p in (res / "evals").iterdir()] == ["sac_s0.csv"]
    rows = list(csv.DictReader((res / "evals" / "sac_s0.csv").open()))
    assert [(r["run_id"], r["method"], r["family"], r["env_steps"]) for r in rows] == [
        ("sac_s0", "sac", "rl", s) for s in ("0", "150", "300")
    ]
    assert rows[-1]["checkpoint"].endswith("sac_s0/checkpoints/step_000000300.zip")
    # provenance (SP-2): pure RL has a config but no dataset; W&B is disabled in tests
    assert {(r["config_path"], r["dataset_repo"], r["dataset_revision"], r["wandb_run_id"]) for r in rows} == {
        ("configs/rl/sac.yaml", "", "", "")
    }
    assert sorted(p.name for p in (res / "eval_details").iterdir()) == [
        "sac_s0__0.json",
        "sac_s0__150.json",
        "sac_s0__300.json",
    ]
