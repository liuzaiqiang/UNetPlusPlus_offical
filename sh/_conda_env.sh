#!/usr/bin/env bash
# Conda 安装根目录和环境 prefix 均可由命令行环境变量覆盖；禁止静默使用 base。
CONDA_BASE="${CONDA_BASE:-}"
if [[ -z "$CONDA_BASE" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  else
    for candidate in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/lzqEnvs/miniconda3" /root/miniconda3; do
      if [[ -f "$candidate/etc/profile.d/conda.sh" ]]; then CONDA_BASE="$candidate"; break; fi
    done
  fi
fi
[[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || { echo "Conda not found; set CONDA_BASE" >&2; exit 1; }
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/unetplusplus}"
# conda.sh 可能访问未定义的 shell 变量，激活期间暂时关闭 nounset。
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u
export CONDA_BASE CONDA_ENV_PREFIX
