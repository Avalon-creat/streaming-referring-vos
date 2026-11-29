#!/usr/bin/env bash
# Create the conda environment and install the pinned dependencies.
#
# Usage:
#   bash scripts/setup_env.sh
#
# Optional environment variables:
#   ENV_NAME     conda environment name (default: rvos)
#   TORCH_INDEX  PyTorch wheel index (default: the CUDA 11.8 build, which runs on
#                NVIDIA drivers >= 520; use .../whl/cu126 or newer on recent drivers)
#   GIT_PROXY    HTTP proxy used only for cloning from GitHub,
#                e.g. http://127.0.0.1:1082
set -euo pipefail

ENV_NAME="${ENV_NAME:-rvos}"
PYTHON_VERSION="3.12"
TORCH_VERSION="2.7.1"
TORCHVISION_VERSION="0.22.1"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu118}"
SAM3_REPO="https://github.com/facebookresearch/sam3.git"
SAM3_COMMIT="31cb7e624e4fe95301b1be1d4e809111593d2e45"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# --- conda environment -------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
    # Non-interactive shells often do not have conda on PATH.
    source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
fi
set +u  # conda's activation scripts reference unset variables
conda activate "$ENV_NAME"
set -u

# --- PyTorch -----------------------------------------------------------------
pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"

# --- SAM 3 (pinned commit, editable install) -----------------------------------
mkdir -p third_party
if [ ! -d third_party/sam3/.git ]; then
    git ${GIT_PROXY:+-c http.proxy="$GIT_PROXY"} clone "$SAM3_REPO" third_party/sam3
fi
if ! git -C third_party/sam3 cat-file -e "$SAM3_COMMIT^{commit}" 2>/dev/null; then
    git -C third_party/sam3 ${GIT_PROXY:+-c http.proxy="$GIT_PROXY"} fetch origin
fi
git -C third_party/sam3 checkout --quiet "$SAM3_COMMIT"
pip install -e third_party/sam3
# Packages that SAM 3's inference code imports but does not declare. SAM 3 needs
# numpy < 2, and imports pkg_resources, which setuptools dropped in version 81.
pip install "numpy>=1.26,<2" "setuptools<81" "pandas<3" \
    pycocotools psutil scikit-learn decord hydra-core

# --- this project ------------------------------------------------------------
pip install -e ".[dev]"

python - <<'PY'
import torch
import sam3  # noqa: F401

print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | "
      f"CUDA available: {torch.cuda.is_available()}")
PY
echo "Environment '$ENV_NAME' is ready."
