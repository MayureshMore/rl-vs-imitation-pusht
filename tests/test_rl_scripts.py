"""Import smoke test for the RL analysis scripts in scripts/.

No other test imports them, so a pushtbench name they import could be renamed or removed with CI
still green (for example `evals_csv()`, which #35 replaces with `load_evals()`). Importing each one
here makes CI fail instead. Their main() isn't run: that needs real result rows.
"""

import importlib.util

import pytest

from pushtbench.results import REPO_ROOT

RL_SCRIPTS = ["compare_shaping.py", "plot_exploration.py", "plot_hover.py"]


@pytest.mark.parametrize("name", RL_SCRIPTS)
def test_rl_script_imports(name):
    path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"rl_script_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)
