#!/usr/bin/env bash
set -euo pipefail
# 同一队列按进程真实退出顺序运行；允许重复 seed 和同 GPU 的其他队列。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == "--worker" ]]; then
  shift
  for seed in "$@"; do
    echo "[QUEUE] start seed=$seed $(date -Is)"
    if ! SEED="$seed" FOREGROUND=1 bash "$PROJECT_DIR/sh/start_train_synapse.sh"; then
      echo "[QUEUE] failed seed=$seed" >&2
      [[ "${CONTINUE_ON_ERROR:-0}" == 1 ]] || exit 1
      continue
    fi
    echo "[QUEUE] finish seed=$seed $(date -Is)"
  done
  exit 0
fi
[[ "${1:-}" == synapse && $# -ge 2 ]] || { echo "Usage: bash sh/run_seed_queue.sh synapse seed [seed ...]" >&2; exit 2; }
shift
for seed in "$@"; do [[ "$seed" =~ ^[0-9]+$ ]] || exit 2; done
mkdir -p "$PROJECT_DIR/logs"
LOG="$PROJECT_DIR/logs/queue_synapse_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup bash "$PROJECT_DIR/sh/run_seed_queue.sh" --worker "$@" >"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" >"$LOG.pid"
printf 'QUEUE_PID=%s\nLOG_FILE=%s\n' "$PID" "$LOG"
