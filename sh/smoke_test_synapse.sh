#!/usr/bin/env bash
set -euo pipefail
# synthetic 不读取真实数据；real 仅训练一个 batch、验证一个病例并严格重载。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-synthetic}" in
  synthetic) exec bash "$PROJECT_DIR/sh/_launch_synapse.sh" synthetic ;;
  real) SMOKE_TEST=1 bash "$PROJECT_DIR/sh/start_train_synapse.sh" ;;
  *) echo "Usage: bash sh/smoke_test_synapse.sh [synthetic|real]" >&2; exit 2 ;;
esac
