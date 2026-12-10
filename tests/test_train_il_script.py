"""scripts/train_il.sh end to end, with lerobot-train stubbed out (no download, no training)."""

import csv
import os
import subprocess
import sys

import pytest

from pushtbench.results import REPO_ROOT


@pytest.mark.skipif(sys.platform == "win32", reason="bash script")
def test_train_il_runs_from_path_with_spaces_and_logs_requested_device(tmp_path):
    # A Python on a path with a space (like a repo under "RL vs Imitations") that skips the training call.
    bindir = tmp_path / "with space"
    bindir.mkdir()
    py = bindir / "python"
    py.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"-m pushtbench.lerobot_train"* ]]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    py.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(py),
        "DEVICE": "cpu",
        "PUSHTBENCH_OUTPUTS": str(tmp_path / "out"),
        "PUSHTBENCH_RESULTS": str(tmp_path / "res"),
    }
    subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "train_il.sh"), "diffusion_keypoints", "0.10", "8"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    with (tmp_path / "res" / "il_runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["run_id"] == "diffusion_keypoints_f0.10_s0"
    assert rows[0]["device"] == "cpu"
