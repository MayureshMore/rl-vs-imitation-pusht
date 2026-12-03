#!/usr/bin/env bash
# Train an imitation policy with lerobot-train on a fixed share of the 206 Push-T demos.
#
#   scripts/train_il.sh <policy> <demo_frac> [steps] [extra lerobot-train args...]
#
#   policy:     diffusion            Diffusion Policy on images (lerobot/pusht), as in the pretrained model
#               act                  ACT on images (lerobot/pusht)
#               diffusion_keypoints  Diffusion Policy on keypoints (lerobot/pusht_keypoints): same
#                                    observation as RL, to separate "images vs state" from "IL vs RL"
#   demo_frac:  0.10 | 0.25 | 0.50 | 1.00   (episode lists in configs/il/demo_subsets.json)
#   steps:      gradient steps (default $IL_STEPS or 50000). The same for every fraction.
#
# Env vars: SEED (0), BATCH_SIZE (64), DEVICE (auto), WANDB_MODE (online), NUM_WORKERS (4),
#           PUSHTBENCH_INITIALS (W&B run name; required unless WANDB_MODE=disabled),
#           VIDEO_BACKEND (pyav, as the pretrained model; torchcodec needs a system FFmpeg).
# Calls pushtbench.lerobot_train = lerobot-train + a fix for training on a subset of episodes.
# Runs again with the same arguments resume from the last checkpoint (Colab disconnects).
# Each session appends its wall-clock hours and GPU to results/il_runs.csv.
# PUSHTBENCH_OUTPUTS / PUSHTBENCH_RESULTS move outputs/ and results/ (smoke tests).
set -euo pipefail

POLICY=${1:?policy: diffusion | act | diffusion_keypoints}
FRAC=${2:?demo fraction: 0.10 | 0.25 | 0.50 | 1.00}
STEPS=${3:-${IL_STEPS:-50000}}
shift $(( $# < 3 ? $# : 3 ))
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-64}
NUM_WORKERS=${NUM_WORKERS:-4}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=${PYTHON:-python}

FRAC_FMT=$("$PY" -c "print(f'{float(\"$FRAC\"):.2f}')")
EPISODES=$("$PY" -c "import json; from pushtbench.demos import episodes_for_frac; print(json.dumps(episodes_for_frac($FRAC_FMT)).replace(' ', ''))")
N_DEMOS=$("$PY" -c "from pushtbench.demos import episodes_for_frac; print(len(episodes_for_frac($FRAC_FMT)))")

case "$POLICY" in
  diffusion)
    DATASET=lerobot/pusht
    POLICY_ARGS=(--policy.type=diffusion) ;;
  diffusion_keypoints)
    DATASET=lerobot/pusht_keypoints
    POLICY_ARGS=(--policy.type=diffusion) ;;
  act)
    # LeRobot's ACT default runs 100 actions open-loop (10 s here). Use Diffusion Policy's
    # horizon so the comparison is about the model, not the chunk length.
    DATASET=lerobot/pusht
    POLICY_ARGS=(--policy.type=act --policy.chunk_size=16 --policy.n_action_steps=8) ;;
  *) echo "unknown policy '$POLICY'" >&2; exit 2 ;;
esac
if [[ -n "${DEVICE:-}" ]]; then POLICY_ARGS+=(--policy.device="$DEVICE"); fi

RUN_ID="${POLICY}_f${FRAC_FMT}_s${SEED}"
# W&B run name per team rule <initials>-<experiment>-s<seed> (pushtbench/tracking.py does the same).
if [[ "${WANDB_MODE:-online}" != disabled && -z "${PUSHTBENCH_INITIALS:-}" ]]; then
  echo "set PUSHTBENCH_INITIALS (mm, zp or sp) for the W&B run name" >&2; exit 2
fi
WANDB_NAME="$(echo "${PUSHTBENCH_INITIALS:-xx}" | tr '[:upper:]' '[:lower:]')-${POLICY}_f${FRAC_FMT}-s${SEED}"
OUT="${PUSHTBENCH_OUTPUTS:-outputs}/il/$RUN_ID"
RES="${PUSHTBENCH_RESULTS:-results}"
SAVE_FREQ=$(( STEPS / 4 ))   # 4 checkpoints -> success vs training steps

# The device training runs on: $DEVICE when set (lerobot-train gets it above), else what LeRobot picks.
GPU=$("$PY" -c "import os, torch; d = os.environ.get('DEVICE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); print('cuda:' + torch.cuda.get_device_name(0) if d.startswith('cuda') else d)")
echo "== $RUN_ID: $N_DEMOS demos from $DATASET, $STEPS steps, batch $BATCH_SIZE, on $GPU"

START=$(date +%s)
if [[ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]]; then
  echo "   resuming from $OUT/checkpoints/last"
  "$PY" -m pushtbench.lerobot_train --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true "$@"
else
  "$PY" -m pushtbench.lerobot_train \
    "${POLICY_ARGS[@]}" \
    --policy.push_to_hub=false \
    --dataset.repo_id="$DATASET" \
    --dataset.episodes="$EPISODES" \
    --dataset.video_backend="${VIDEO_BACKEND:-pyav}" \
    --output_dir="$OUT" \
    --job_name="$WANDB_NAME" \
    --seed="$SEED" \
    --steps="$STEPS" \
    --batch_size="$BATCH_SIZE" \
    --num_workers="$NUM_WORKERS" \
    --save_freq="$SAVE_FREQ" \
    --eval_freq=0 \
    --log_freq=200 \
    --wandb.enable=true \
    --wandb.project="${WANDB_PROJECT:-rl-vs-imitation-pusht}" \
    --wandb.mode="${WANDB_MODE:-online}" \
    --wandb.disable_artifact=true \
    "$@"
fi
END=$(date +%s)

HOURS=$("$PY" -c "print(round(($END - $START) / 3600, 4))")
mkdir -p "$RES"
[[ -f "$RES/il_runs.csv" ]] || echo "timestamp,run_id,policy,dataset,demo_frac,n_demos,steps,batch_size,seed,device,session_hours,output_dir" > "$RES/il_runs.csv"
echo "$(date +%Y-%m-%dT%H:%M:%S),$RUN_ID,$POLICY,$DATASET,$FRAC_FMT,$N_DEMOS,$STEPS,$BATCH_SIZE,$SEED,$GPU,$HOURS,$OUT" >> "$RES/il_runs.csv"
echo "== $RUN_ID finished: $HOURS h this session. Next: python scripts/eval_il.py $RUN_ID"
