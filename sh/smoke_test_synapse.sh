#!/usr/bin/env bash
set -euo pipefail
# synthetic 不读取真实数据；real 仅训练一个 batch、验证一个病例并严格重载。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-synthetic}" in
  synthetic)
    mkdir -p "$PROJECT_DIR/logs"
    LOG="$PROJECT_DIR/logs/synthetic_$(date +%Y%m%d_%H%M%S)_$$.log"
    nohup bash "$PROJECT_DIR/sh/_launch_synapse.sh" synthetic >"$LOG" 2>&1 </dev/null &
    PID=$!
    echo "$PID" >"$LOG.pid"
    printf 'PID=%s\nLOG_FILE=%s\n' "$PID" "$LOG"
    ;;
  real) SMOKE_TEST=1 bash "$PROJECT_DIR/sh/start_train_synapse.sh" ;;
  *) echo "Usage: bash sh/smoke_test_synapse.sh [synthetic|real]" >&2; exit 2 ;;
esac
