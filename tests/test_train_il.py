"""scripts/train_il.sh: resume after a disconnect, and training hours from cut-off sessions.

The trainer is replaced by a stub (via PYTHON=), so these run in seconds with no GPU or download.
"""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pushtbench import lerobot_train

REPO = Path(__file__).resolve().parents[1]
RUN_ID = "diffusion_keypoints_f0.10_s0"

# Windows resolves `bash` to WSL, not the Git Bash the script is written for; CI runs on Linux.
needs_bash = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX bash")


@pytest.fixture
def run_script(tmp_path):
    """Run train_il.sh with lerobot-train replaced by a stub that records its arguments."""
    stub = tmp_path / "python"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1 $2" == "-m pushtbench.lerobot_train" ]]; then\n'
        f'  echo "$*" >> "{tmp_path}/calls"; exit "${{STUB_EXIT:-0}}"\n'
        "fi\n"
        f'exec "{sys.executable}" "$@"\n'
    )
    stub.chmod(0o755)

    def run(stub_exit=0):
        env = os.environ | {
            "PYTHON": str(stub),
            "PYTHONPATH": str(REPO),
            "PUSHTBENCH_OUTPUTS": (tmp_path / "outputs").as_posix(),
            "PUSHTBENCH_RESULTS": (tmp_path / "results").as_posix(),
            "WANDB_MODE": "disabled",
            "STUB_EXIT": str(stub_exit),
        }
        cmd = ["bash", str(REPO / "scripts" / "train_il.sh"), "diffusion_keypoints", "0.10", "8"]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        calls = (tmp_path / "calls").read_text().splitlines() if (tmp_path / "calls").exists() else []
        rows = list(csv.DictReader((tmp_path / "results" / "il_runs.csv").open()))
        return proc, calls, rows

    run.tmp = tmp_path
    return run


def make_checkpoint(root: Path, step: int, complete: bool) -> None:
    d = root / "outputs" / "il" / RUN_ID / "checkpoints" / f"{step:06d}"
    (d / "pretrained_model").mkdir(parents=True)
    (d / "pretrained_model" / "train_config.json").write_text("{}")
    if complete:
        (d / lerobot_train.COMPLETE_MARKER).touch()


@needs_bash
def test_fresh_run_and_crash_both_log_a_row(run_script):
    t0 = time.monotonic()
    proc, calls, rows = run_script()
    # run_script reads output through a pipe, like Colab's `!bash`: if the heartbeat's `sleep` held
    # stdout open, this would take over 60 s instead of a few seconds
    assert time.monotonic() - t0 < 30
    assert proc.returncode == 0, proc.stderr
    assert "--save_freq=2" in calls[-1] and "--resume=true" not in calls[-1]
    proc, calls, rows = run_script(stub_exit=1)
    assert proc.returncode == 1
    assert [r["run_id"] for r in rows] == [RUN_ID, RUN_ID]  # the crashed session still counts


@needs_bash
def test_resume_skips_a_checkpoint_cut_off_mid_save(run_script):
    make_checkpoint(run_script.tmp, 2, complete=True)
    make_checkpoint(run_script.tmp, 4, complete=False)  # disconnect during the save of step 4
    proc, calls, _ = run_script()
    assert proc.returncode == 0, proc.stderr
    assert "--resume=true" in calls[-1]
    assert f"checkpoints/{2:06d}/pretrained_model/train_config.json" in calls[-1]


@needs_bash
def test_session_cut_off_by_a_disconnect_is_logged_on_the_next_run(run_script):
    started, last_seen = int(time.time()) - 7200, int(time.time()) - 3600
    heartbeat = run_script.tmp / "results" / ".il_open" / RUN_ID
    heartbeat.parent.mkdir(parents=True)
    heartbeat.write_bytes(f"{started} {last_seen} cuda:Tesla T4\n".encode())  # LF, as bash writes it
    proc, _, rows = run_script()
    assert proc.returncode == 0, proc.stderr
    assert not heartbeat.exists()
    recovered = rows[0]
    assert float(recovered["session_hours"]) == pytest.approx(1.0)
    assert recovered["device"] == "cuda:Tesla T4"
    assert recovered["timestamp"] == time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(last_seen))


def test_marker_is_written_only_after_the_save_returns(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(lerobot_train, "_save_checkpoint", lambda d, *a, **k: saved.append(d))
    lerobot_train._save_checkpoint_and_mark(tmp_path, step=2)
    assert saved == [tmp_path] and (tmp_path / lerobot_train.COMPLETE_MARKER).is_file()

    def cut_off(d, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(lerobot_train, "_save_checkpoint", cut_off)
    with pytest.raises(KeyboardInterrupt):
        lerobot_train._save_checkpoint_and_mark(tmp_path / "000004", step=4)
    assert not (tmp_path / "000004" / lerobot_train.COMPLETE_MARKER).exists()


def test_patch_wraps_save_checkpoint(monkeypatch):
    import lerobot.scripts.lerobot_train as lt

    for name in ("make_dataset", "EpisodeAwareSampler", "save_checkpoint"):
        monkeypatch.setattr(lt, name, getattr(lt, name))
    lerobot_train.patch()
    assert lt.save_checkpoint is lerobot_train._save_checkpoint_and_mark
