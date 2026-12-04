#!/usr/bin/env bash
# Start the server, run a streaming benchmark, stop it. Serializes on one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${QWEN4_MODEL:-$HOME/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL}"
PORT="${QWEN4_BENCH_PORT:-18090}"
CTX="${QWEN4_BENCH_CTX:-2048}"
CHUNK="${QWEN4_BENCH_CHUNK:-32}"
MAXTOK="${QWEN4_BENCH_TOKENS:-16}"

EXTRA=()
if [[ "${QWEN4_BENCH_METAL:-0}" == "1" ]]; then
  EXTRA+=(--metal-lib "${QWEN4_METAL_LIB:-../optimizations/native-metal/build/libqwen4-kernels.dylib}")
else
  EXTRA+=(--no-metal)
fi

./build/qwen4-server --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --ctx "$CTX" --threads 8 --chunk "$CHUNK" "${EXTRA[@]}" > /tmp/qwen4-bench-server.log 2>&1 &
PID=$!
trap 'kill -INT $PID 2>/dev/null || true; wait $PID 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do
  if curl -sf --max-time 1 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  sleep 1
done

echo "backend: $(curl -s "http://127.0.0.1:$PORT/health")"
for p in "Hello" "The capital of France is" "Write a short Python function that returns the sum of a list."; do
  echo "--- prompt: $p"
  python3 scripts/bench_http.py --base "http://127.0.0.1:$PORT" --prompt "$p" --max-tokens "$MAXTOK"
done
