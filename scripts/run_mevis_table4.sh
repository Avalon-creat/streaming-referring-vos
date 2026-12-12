#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
python scripts/table4_verify.py
out=${TABLE4_OUTPUT:-/root/autodl-tmp/rvos/mevis_table4_793}
qwen=/root/venvs/rvos-qwen35/bin/python
runner=scripts/mevis_table4.py
"$qwen" "$runner" inventory --output "$out"
conda run --no-capture-output -n rvos python "$runner" prepare --output "$out"
conda run --no-capture-output -n rvos python "$runner" generate --output "$out"
"$qwen" "$runner" select --output "$out"
conda run --no-capture-output -n rvos python "$runner" score --output "$out"
