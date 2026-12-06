#!/usr/bin/env bash
set -euo pipefail
# 3090Ti 采用 CUDA 12.1 wheel，要求驱动兼容；可覆盖镜像、环境位置。
# 不升级现有 base，也不覆盖已存在的其他模型环境。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_DIR/sh/_conda_env.sh"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
export PIP_INDEX_URL PYTHONNOUSERSITE=1
if [[ ! -x "$CONDA_ENV_PREFIX/bin/python" ]]; then
  conda create -y -p "$CONDA_ENV_PREFIX" python=3.10 pip
fi
PY="$CONDA_ENV_PREFIX/bin/python"
"$PY" -m pip install "torch==2.5.1" --index-url "$TORCH_INDEX_URL"
"$PY" -m pip install "numpy==1.26.4" "scipy==1.11.4" "batchgenerators==0.25.1" \
  "MedPy==0.5.2" "h5py==3.11.0" "matplotlib==3.8.4" "segmentation-mask-overlay==0.3.4" \
  "thop==0.1.1.post2209072238" "Pillow==10.4.0" "SimpleITK==2.4.0" "dicom2nifti==2.5.1" "nibabel==5.2.1" "tifffile==2024.8.30" "pandas==2.2.3" "scikit-learn==1.5.2" "scikit-image==0.24.0" "tqdm==4.66.5"
"$PY" -m pip install --no-deps -e "$PROJECT_DIR/pytorch"
"$PY" -c 'import torch,h5py,medpy,batchgenerators,segmentation_mask_overlay; from nnunet.network_architecture.generic_UNetPlusPlus import Generic_UNetPlusPlus; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA unavailable"'
"$PY" -m pip check
echo "Install/import checks completed; run synthetic and real data smoke tests separately."
