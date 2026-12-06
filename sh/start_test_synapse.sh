#!/usr/bin/env bash
set -euo pipefail
# 完整 checkpoint 必须显式提供；不自动挑选测试集最好的权重。
CHECKPOINT="${CHECKPOINT:-${1:-}}"
[[ -n "$CHECKPOINT" && -f "$CHECKPOINT" ]] || { echo "Set CHECKPOINT to existing .pth" >&2; exit 2; }
CHECKPOINT="$(realpath "$CHECKPOINT")"
export SAVE_PNG="${SAVE_PNG:-1}"
export SAVE_PROBABILITY="${SAVE_PROBABILITY:-0}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$(dirname "$CHECKPOINT")/test_$(date +%Y%m%d_%H%M%S)_$$.log"
export RUN_LOG="$LOG"
nohup bash "$PROJECT_DIR/sh/_launch_synapse.sh" test --checkpoint "$CHECKPOINT" >"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" >"$LOG.pid"
printf 'PID=%s\nLOG_FILE=%s\n' "$PID" "$LOG"
