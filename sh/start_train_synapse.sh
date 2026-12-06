#!/usr/bin/env bash
set -euo pipefail
# 关键超参数可直接在命令前覆盖；224 是 EMCAD 对齐尺寸，2 是未验收的保守 batch。
export IMG_SIZE="${IMG_SIZE:-224}"
export BATCH_SIZE="${BATCH_SIZE:-2}"
export BASE_FEATURES="${BASE_FEATURES:-30}"
export MAX_EPOCHS="${MAX_EPOCHS:-1000}"
export BASE_LR="${BASE_LR:-0.01}"
export SEED="${SEED:-2222}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
# 仅 Synapse 支持按测试 Dice 动态排名；这不是无偏测试模型选择。
export MONITOR_TEST="${MONITOR_TEST:-1}"
export SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
export SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-6}"
export SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-75}"
export SAVE_LAST="${SAVE_LAST:-1}"
export METRIC_PROTOCOL="${METRIC_PROTOCOL:-author}"
export SMOKE_TEST="${SMOKE_TEST:-0}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$PROJECT_DIR/logs"
LOG="$PROJECT_DIR/logs/train_synapse_seed${SEED}_$(date +%Y%m%d_%H%M%S)_$$.log"
export RUN_LOG="$LOG"
export PROFILE_MODEL="${PROFILE_MODEL:-1}"
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  printf 'LOG_FILE=%s\n' "$LOG"
  exec bash "$PROJECT_DIR/sh/_launch_synapse.sh" train >"$LOG" 2>&1
fi
nohup bash "$PROJECT_DIR/sh/_launch_synapse.sh" train >"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" >"$LOG.pid"
printf 'PID=%s\nLOG_FILE=%s\n' "$PID" "$LOG"
