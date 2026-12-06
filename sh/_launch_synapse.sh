#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_DIR/sh/_conda_env.sh"
PYTHON_BIN="$CONDA_ENV_PREFIX/bin/python"
[[ -x "$PYTHON_BIN" ]] || { echo "Missing environment; run install_unetplusplus.sh" >&2; exit 1; }
set +u
conda activate "$CONDA_ENV_PREFIX"
set -u
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
cd "$PROJECT_DIR"
exec "$PYTHON_BIN" -u reproduction/synapse.py "$@"
