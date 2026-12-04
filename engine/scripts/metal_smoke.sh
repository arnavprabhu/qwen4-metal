#!/usr/bin/env bash
# One sequential Metal smoke, matching the coordinator's native-metal run.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${QWEN4_MODEL:-$HOME/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL}"
exec ./build/qwen4-server --model "$MODEL" --host 127.0.0.1 \
  --smoke "${1:-Say hello in one short sentence.}" \
  --max-tokens "${QWEN4_SMOKE_TOKENS:-1}" --ctx 1024 --threads 8 --chunk 16 \
  --temperature 0 --metal --verbose
