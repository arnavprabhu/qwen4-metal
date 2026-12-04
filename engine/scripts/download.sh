#!/usr/bin/env bash
# Download the exact Unsloth UD-Q4_K_XL split into the oMLX model directory.
# Uses the Hugging Face `hf` CLI (or huggingface-cli fallback).
set -euo pipefail
DEST="${QWEN4_MODEL_DIR:-$HOME/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF}"
REPO="unsloth/Qwen4-35B-A3B-GGUF"
REV="a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3"
mkdir -p "$DEST"
if command -v hf >/dev/null 2>&1; then
  hf download "$REPO" --revision "$REV" --local-dir "$DEST" \
    --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO" --revision "$REV" --local-dir "$DEST" \
    --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf"
else
  echo "install the hf CLI: pip install -U huggingface_hub[cli]" >&2
  exit 1
fi
echo "model: $DEST/UD-Q4_K_XL"
