import os
import subprocess

import pytest

from pushtbench.results import REPO_ROOT
from pushtbench.tracking import wandb_run_name


@pytest.mark.parametrize(
    "run_id, name",
    [
        ("sac_s0", "mm-sac-s0"),
        ("hybrid_bc_sac_f0.10_s2", "mm-hybrid_bc_sac_f0.10-s2"),
        ("diffusion_keypoints_f0.25_s1", "mm-diffusion_keypoints_f0.25-s1"),
        ("ucb_s0", "mm-ucb-s0"),
        ("random", "mm-random"),
    ],
)
def test_run_names_follow_team_rule(run_id, name):
    assert wandb_run_name(run_id, initials="MM") == name


def test_run_name_needs_initials(monkeypatch):
    monkeypatch.delenv("PUSHTBENCH_INITIALS", raising=False)
    with pytest.raises(ValueError, match="PUSHTBENCH_INITIALS"):
        wandb_run_name("sac_s0")
    monkeypatch.setenv("PUSHTBENCH_INITIALS", "sp")
    assert wandb_run_name("sac_s0") == "sp-sac-s0"


@pytest.mark.skipif(os.name == "nt", reason="needs bash")
def test_train_il_sh_uses_the_same_name():
    """train_il.sh builds the LeRobot job name (= W&B run name) in bash; check it matches tracking.py."""
    script = (REPO_ROOT / "scripts" / "train_il.sh").read_text()
    line = next(x for x in script.splitlines() if x.startswith("WANDB_NAME="))
    out = subprocess.run(
        [
            "bash",
            "-c",
            f"PUSHTBENCH_INITIALS=ZP POLICY=diffusion_keypoints FRAC_FMT=0.25 SEED=1; {line}; echo $WANDB_NAME",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == wandb_run_name("diffusion_keypoints_f0.25_s1", initials="zp")
