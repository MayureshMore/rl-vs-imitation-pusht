"""Write the fixed, nested demo subsets used by every method: configs/il/demo_subsets.json.

    python scripts/make_subsets.py

10% = 21, 25% = 52, 50% = 103, 100% = 206 episodes. Each smaller set is inside the next one,
so a curve over demo counts only ever adds data. Rerunning gives the same file.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pushtbench.demos import N_EPISODES, SUBSET_FRACS, SUBSET_SEED, SUBSETS_PATH, make_subsets

subsets = make_subsets(N_EPISODES, SUBSET_FRACS, SUBSET_SEED)
keys = sorted(subsets, key=float)
for small, big in zip(keys, keys[1:], strict=False):
    assert set(subsets[small]) <= set(subsets[big]), "subsets must be nested"
SUBSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
SUBSETS_PATH.write_text(
    json.dumps(
        {
            "dataset": "lerobot/pusht (images) and lerobot/pusht_keypoints (same 206 episodes)",
            "seed": SUBSET_SEED,
            "counts": {k: len(v) for k, v in subsets.items()},
            "subsets": subsets,
        },
        indent=1,
    )
    + "\n"
)
print(f"wrote {SUBSETS_PATH}: " + ", ".join(f"{float(k):.0%} -> {len(v)} episodes" for k, v in subsets.items()))
