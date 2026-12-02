#!/usr/bin/env bash
# Run one pushtbench module for several seeds in parallel (CPU), one log file per seed.
#
#   scripts/run_seeds.sh <tag> <module> [args...]
#   scripts/run_seeds.sh sac train_rl --algo sac
#   scripts/run_seeds.sh ppo train_rl --algo ppo
#   scripts/run_seeds.sh bc_sac train_rl --algo sac --bc-init
#   scripts/run_seeds.sh ucb run_ucb --mode ucb
#   SEEDS="0 1 2 3 4" scripts/run_seeds.sh sac train_rl --algo sac
#
# Logs: outputs/logs/<tag>_s<seed>.log. Each process uses 2 torch threads (--threads).
set -euo pipefail
TAG=${1:?tag}; MODULE=${2:?module, e.g. train_rl}; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=${PYTHON:-python}
mkdir -p outputs/logs
pids=()
for s in ${SEEDS:-0 1 2}; do
  log="outputs/logs/${TAG}_s${s}.log"
  echo "starting $MODULE seed $s -> $log"
  "$PY" -u -m "pushtbench.$MODULE" --seed "$s" "$@" > "$log" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
[[ $status -eq 0 ]] && echo "all seeds finished" || echo "at least one seed failed: check outputs/logs/${TAG}_s*.log"
exit $status
