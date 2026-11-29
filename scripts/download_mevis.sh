#!/usr/bin/env bash
# Download the Val^u split of MeViS (50 videos with ground-truth masks) into
# data/mevis/valid_u/ and unpack its frames.
#
# MeViS is released under CC BY-NC-SA 4.0 for non-commercial research.
#
# Usage:
#   bash scripts/download_mevis.sh
#
# Optional environment variables:
#   HF_ENDPOINT  Hugging Face endpoint (default: https://huggingface.co);
#                set to a mirror such as https://hf-mirror.com if needed
set -euo pipefail

HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
BASE_URL="$HF_ENDPOINT/datasets/FudanCVL/MeViSv2/resolve/main/valid_u"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$ROOT/data/mevis/valid_u"
mkdir -p "$TARGET"

for name in meta_expressions_v2.json mask_dict.json JPEGImages.tar; do
    curl --location --fail --continue-at - --output "$TARGET/$name" "$BASE_URL/$name"
done

tar --extract --file "$TARGET/JPEGImages.tar" --directory "$TARGET"
rm "$TARGET/JPEGImages.tar"
echo "MeViS Val^u is ready in $TARGET"
