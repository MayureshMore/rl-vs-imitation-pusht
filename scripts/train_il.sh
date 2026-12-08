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
#           VIDEO_BACKEND (pyav, as the pretrained model; torchcodec needs a system FFmpeg).
# Calls pushtbench.lerobot_train = lerobot-train + a fix for training on a subset of episodes.
# Runs again with the same arguments resume from the last checkpoint (Colab disconnects).
# Each session appends its wall-clock hours and GPU to results/il_runs.csv, including sessions
# cut off by a disconnect (logged on the next run; see the heartbeat below).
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
OUT="${PUSHTBENCH_OUTPUTS:-outputs}/il/$RUN_ID"
RES="${PUSHTBENCH_RESULTS:-results}"
SAVE_FREQ=$(( STEPS >= 4 ? STEPS / 4 : 1 ))   # 4 checkpoints -> success vs training steps

# The device training runs on: $DEVICE when set (lerobot-train gets it above), else what LeRobot picks.
GPU=$("$PY" -c "import os, torch; d = os.environ.get('DEVICE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); print('cuda:' + torch.cuda.get_device_name(0) if d.startswith('cuda') else d)")
echo "== $RUN_ID: $N_DEMOS demos from $DATASET, $STEPS steps, batch $BATCH_SIZE, on $GPU"

# Training hours go to results/il_runs.csv, one row per session. A Colab disconnect kills this
# script before it can write its row, so a heartbeat file under results/ records the session's
# start, last-seen time and device every minute. The next run of the same RUN_ID logs a leftover
# heartbeat as that session's row before it starts (accurate to about a minute).
OPEN="$RES/.il_open/$RUN_ID"
mkdir -p "$RES/.il_open"
log_session() {   # <start epoch s> <end epoch s> <device>; the row is timestamped at the end
HOURS=$("$PY" -c "print(round(($2 - $1) / 3600, 4))")
DEV=$3
[[ -f "$RES/il_runs.csv" ]] || echo "timestamp,run_id,policy,dataset,demo_frac,n_demos,steps,batch_size,seed,device,session_hours,output_dir" > "$RES/il_runs.csv"
echo "$(date -d "@$2" +%Y-%m-%dT%H:%M:%S 2>/dev/null || date -r "$2" +%Y-%m-%dT%H:%M:%S),$RUN_ID,$POLICY,$DATASET,$FRAC_FMT,$N_DEMOS,$STEPS,$BATCH_SIZE,$SEED,$DEV,$HOURS,$OUT" >> "$RES/il_runs.csv"
}
if [[ -f "$OPEN" ]]; then
  # A write cut off mid-way can leave the file empty or with one field: don't let that stop this
  # run (or every later one), just skip that session's row.
  OLD_START="" OLD_END="" OLD_DEV=""
  read -r OLD_START OLD_END OLD_DEV < "$OPEN" || true
  if [[ "$OLD_START" =~ ^[0-9]+$ && "$OLD_END" =~ ^[0-9]+$ ]]; then
    log_session "$OLD_START" "$OLD_END" "${OLD_DEV:-unknown}"
    echo "   logged $HOURS h from an interrupted session of $RUN_ID"
  else
    echo "   warning: unreadable heartbeat $OPEN (cut off mid-write); that session's hours are not logged" >&2
  fi
  rm -f "$OPEN"
fi

START=$(date +%s)
echo "$START $START $GPU" > "$OPEN"
# Its output goes to /dev/null: otherwise its `sleep` keeps the script's stdout open after the script
# ends, and a reader on a pipe (Colab's `!bash`, subprocess.run) waits up to a minute for it.
( while sleep 60 && kill -0 $$ 2>/dev/null; do echo "$START $(date +%s) $GPU" > "$OPEN"; done ) >/dev/null 2>&1 &
HEARTBEAT=$!
finish() {
  kill "$HEARTBEAT" 2>/dev/null || true
  log_session "$START" "$(date +%s)" "$GPU"
  rm -f "$OPEN"
  echo "== $RUN_ID stopped: $HOURS h this session. Next: python scripts/eval_il.py $RUN_ID"
}
trap finish EXIT   # also on a crash or Ctrl-C, so those hours count too

# Resume from checkpoints/last, or, if `last` (a symlink) is missing, e.g. on a filesystem without
# symlinks, from the newest numbered checkpoint that finished saving: pushtbench.lerobot_train
# writes a COMPLETE file into a checkpoint folder only after the whole save returns, so a folder
# cut off mid-save is skipped. Step folders are zero-padded, so `sort` orders them by step.
CKPT=""
if [[ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]]; then
  CKPT="$OUT/checkpoints/last"
elif compgen -G "$OUT/checkpoints/[0-9]*/COMPLETE" > /dev/null; then
  CKPT=$(ls -d "$OUT"/checkpoints/[0-9]*/COMPLETE | sort | tail -n 1)
  CKPT=${CKPT%/COMPLETE}
fi
if [[ -n "$CKPT" ]]; then
  echo "   resuming from $CKPT"
  "$PY" -m pushtbench.lerobot_train --config_path="$CKPT/pretrained_model/train_config.json" --resume=true "$@"
else
  # Nothing to resume from. A session cut off before its first save still leaves $OUT behind (W&B
  # creates it at start-up), and lerobot-train refuses an existing output dir unless it resumes, so
  # move it aside rather than lose it.
  if [[ -e "$OUT" ]]; then
    MOVED="$OUT.no-checkpoint-$(date +%s)"
    mv "$OUT" "$MOVED"
    echo "   no finished checkpoint in $OUT: moved it to $MOVED and starting fresh"
  fi
  "$PY" -m pushtbench.lerobot_train \
    "${POLICY_ARGS[@]}" \
    --policy.push_to_hub=false \
    --dataset.repo_id="$DATASET" \
    --dataset.episodes="$EPISODES" \
    --dataset.video_backend="${VIDEO_BACKEND:-pyav}" \
    --output_dir="$OUT" \
    --job_name="$RUN_ID" \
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
