import pytest


@pytest.fixture(autouse=True)
def isolated_results(tmp_path, monkeypatch):
    """Never let a test write into the real results/ or outputs/, or reach W&B."""
    monkeypatch.setenv("PUSHTBENCH_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("PUSHTBENCH_OUTPUTS", str(tmp_path / "outputs"))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    return tmp_path


def hub_available() -> bool:
    try:
        from pushtbench.demos import load_frames

        load_frames()
        return True
    except Exception:
        return False
