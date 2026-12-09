#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
mkdir -p outputs
out=$(mktemp -d "outputs/mevis12_short_e2e.XXXXXXXX")
echo "Experiment output: $PWD/$out"
git rev-parse HEAD > "$out/commit.txt"
sam_python=${SAM_PYTHON:-python}
qwen_python=${QWEN_PYTHON:-/root/venvs/rvos-qwen35/bin/python}
split=${MEVIS_SPLIT:-data/mevis/valid_u}
sam3=${SAM3_CHECKPOINT:-checkpoints/sam3.pt}
model=${QWEN_MODEL:-/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B}
for arm in short short_repeat; do
    "$sam_python" scripts/mevis_short_e2e.py generate --arm "$arm" --output "$out" --split "$split" --sam3 "$sam3"
    "$qwen_python" scripts/mevis_short_e2e.py select --arm "$arm" --output "$out" --model "$model"
done
"$sam_python" scripts/mevis_short_e2e.py score --output "$out" --split "$split"
echo "Report: $PWD/$out/report.json"
