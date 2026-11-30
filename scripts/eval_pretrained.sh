#!/usr/bin/env bash
# Week 6, step 1: reproduce the pretrained Diffusion Policy (lerobot/diffusion_pusht) before
# training anything. Its model card reports 65.4% success over 500 episodes (LeRobot@3c0a209).
# 50 episodes give a 95% interval of roughly +/-13 points, so ~52-78% counts as reproduced.
#
#   scripts/eval_pretrained.sh [device]        # device: cuda | mps | cpu
#
# The Hub checkpoint predates LeRobot 0.4's processor pipelines, so it is migrated once into
# outputs/pretrained/diffusion_pusht (downloads ~1 GB).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=${PYTHON:-python}
DEVICE_ARGS=()
[[ -n "${1:-}" ]] && DEVICE_ARGS=(--device "$1")
MIGRATED=outputs/pretrained/diffusion_pusht

if [[ ! -f "$MIGRATED/policy_preprocessor.json" ]]; then
  $PY -m lerobot.processor.migrate_policy_normalization \
    --pretrained-path lerobot/diffusion_pusht --output-dir "$MIGRATED"
fi

# The shared evaluation (50 episodes, seeds 1000-1049), with a success and a failure GIF.
$PY -m pushtbench.evaluate --policy lerobot --path "$MIGRATED" ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"} \
  --method pretrained_diffusion --family baseline --run-id pretrained_diffusion \
  --n-demos 206 --demo-frac 1.0 --train-steps 175000 \
  --notes "lerobot/diffusion_pusht, 175k-step checkpoint; model card: 65.4% over 500 eps" --gifs

# Optional cross-check with LeRobot's own evaluator on the same 50 seeds:
#   lerobot-eval --policy.path=$MIGRATED --env.type=pusht --eval.n_episodes=50 \
#     --eval.batch_size=10 --seed=1000 --output_dir=outputs/pretrained/lerobot_eval
