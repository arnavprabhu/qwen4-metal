#!/usr/bin/env bash
# Open the model metadata, verify qwen4exp tensors, exercise the tokenizer.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${QWEN4_MODEL:-$HOME/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL}"
./build/qwen4-inspect --model "$MODEL" "$@"
