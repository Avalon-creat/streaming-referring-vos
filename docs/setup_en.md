# Setup

[中文](setup.md) | English

## Requirements

- Linux with an NVIDIA GPU with at least 24 GB of memory (developed on an L40, 48 GB)
- conda
- Access to GitHub (a proxy can be passed for the clone step, see below)

## Install

```bash
bash scripts/setup_env.sh
conda activate rvos
```

The script creates a Python 3.12 environment, installs PyTorch 2.7.1, clones
SAM 3 into `third_party/sam3` at a pinned commit and installs it in editable
mode, then installs this package.

If GitHub is only reachable through a proxy:

```bash
GIT_PROXY=http://127.0.0.1:1082 bash scripts/setup_env.sh
```

### Which PyTorch build

The SAM 3 README recommends CUDA 12.6 or newer. The CUDA version a machine can
run is capped by its NVIDIA driver, so the script defaults to the CUDA 11.8
build of PyTorch 2.7.1, which works with drivers from 520 upwards. On a recent
driver, pick a newer build:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/setup_env.sh
```

## Model weights

### SAM 3

The SAM 3 checkpoint is released under the SAM License through the gated
Hugging Face repository `facebook/sam3`. If you have access, download `sam3.pt`
from there into `checkpoints/`. Otherwise, the same file can be fetched from the
ModelScope mirror, with a checksum check:

```bash
bash scripts/download_weights.sh
```

### Qwen2.5-VL

The scripts expect Qwen2.5-VL-7B-Instruct in
`checkpoints/Qwen2.5-VL-7B-Instruct` (about 17 GB). From Hugging Face:

```bash
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct \
    --local-dir checkpoints/Qwen2.5-VL-7B-Instruct
```

or from ModelScope:

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct \
    --local_dir checkpoints/Qwen2.5-VL-7B-Instruct
```

Another model directory can be given to the scripts with `--vlm`.

## Data

The `valid_u` split of MeViS (50 videos with ground-truth masks, CC BY-NC-SA
4.0) is downloaded into `data/mevis/valid_u/` by:

```bash
bash scripts/download_mevis.sh
```

Set `HF_ENDPOINT` to a mirror, such as `https://hf-mirror.com`, if Hugging Face
is not reachable directly.

## Directory layout

```
docs/          documentation
scripts/       command-line entry points and setup scripts
src/rvos/      the Python package
tests/         unit tests
third_party/   external code at pinned commits (git-ignored)
checkpoints/   model weights (git-ignored)
data/          datasets and test videos (git-ignored)
outputs/       run outputs (git-ignored)
logs/          run logs (git-ignored)
```
