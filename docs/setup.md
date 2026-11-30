# Setup

## Laptop (RL, BC, hybrids, bandit, evaluation)

```bash
conda env create -f environment.yml      # Python 3.10 + this repo + pinned LeRobot / SB3
conda activate pusht
pip uninstall -y opencv-python opencv-python-headless
pip install opencv-python-headless==4.12.0.88
python scripts/make_subsets.py           # writes configs/il/demo_subsets.json (already committed)
pytest -q                                # ~10 s
wandb login                              # once
```

Tested with: LeRobot 0.4.4, gym-pusht 0.1.8, Stable-Baselines3 2.9.2, Gymnasium 1.4.0,
torch 2.10.0, Python 3.10, macOS on an M3 Max (14 cores).

The plan's `pip install -e ".[pusht]"` (from a LeRobot clone) and `pip install "lerobot[pusht]==0.4.4"`
(what `pyproject.toml` does) install the same thing; pinning the release keeps runs comparable.

### Why the OpenCV step

`gym-pusht` depends on `opencv-python` and LeRobot on `opencv-python-headless`. Both install the
same `cv2` package, and on macOS the result loads two copies of SDL2 (one from OpenCV, one from
pygame), with a warning per class that this "may cause spurious casting failures and mysterious
crashes". Keeping only the headless build removes it. `pip check` will then complain about
gym-pusht's requirement; that is expected and harmless.

## GPU (Diffusion Policy and ACT)

Use [notebooks/train_il_colab.ipynb](../notebooks/train_il_colab.ipynb) on Colab or Kaggle. It
clones this repo into Google Drive (so checkpoints survive a disconnect), installs it, runs
`scripts/train_il.sh` for every setting and scores the checkpoints with the shared evaluation.

Rerunning `scripts/train_il.sh` with the same arguments resumes from the last checkpoint, and each
session's hours are appended to `results/il_runs.csv`, so a disconnect doesn't lose compute
accounting.

## Gotchas found while setting up

* **`reset_to_state` doesn't put the T where you asked.** gym-pusht sets the block position and
  then the angle, and pymunk rotates about the centre of gravity, so the T lands up to ~90 px away.
  `pushtbench.envs.reset_to_keypoints` solves for the position to pass; replaying demos from it
  matches the dataset to < 1 px.
* **The pretrained `lerobot/diffusion_pusht` predates LeRobot 0.4's processor files.**
  `scripts/eval_pretrained.sh` migrates it once with `lerobot.processor.migrate_policy_normalization`.
* **Shapely errors on float32 keypoints.** The T's two rectangles share an edge; after float32
  rounding a MultiPolygon of them is invalid. `coverage_from_keypoints` intersects rectangle by
  rectangle instead, which gives exactly the env's coverage (tested).
