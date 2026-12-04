#!/usr/bin/env bash
# Start the loopback OpenAI-compatible server.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${QWEN4_MODEL:-$HOME/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL}"
PORT="${QWEN4_PORT:-8080}"
CTX="${QWEN4_CTX:-16384}"
THREADS="${QWEN4_THREADS:-0}"
CHUNK="${QWEN4_CHUNK:-64}"
EXTRA=()
if [[ "${QWEN4_METAL:-0}" == "1" ]]; then EXTRA+=(--metal); fi
exec ./build/qwen4-server --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --ctx "$CTX" --threads "$THREADS" --chunk "$CHUNK" "${EXTRA[@]}" "$@"
