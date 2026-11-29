#!/usr/bin/env bash
# Download the SAM 3 checkpoint into checkpoints/ and verify its checksum.
#
# The official source is the gated Hugging Face repository `facebook/sam3`,
# which requires an approved access request. This script fetches the same file
# from the ModelScope mirror. Use of the weights is subject to the SAM License.
#
# Usage:
#   bash scripts/download_weights.sh
set -euo pipefail

URL="https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt"
SHA256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$ROOT/checkpoints/sam3.pt"
mkdir -p "$ROOT/checkpoints"

curl --location --fail --continue-at - --output "$TARGET" "$URL"
echo "$SHA256  $TARGET" | sha256sum --check -
