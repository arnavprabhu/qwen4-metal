#!/usr/bin/env bash
# Sequential smoke test. CPU by default; pass --metal to exercise the plug-in.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${QWEN4_MODEL:-$HOME/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL}"

echo "== tokenizer =="
./build/test_tokenizer

echo "== metadata / tensor table =="
./build/qwen4-inspect --model "$MODEL" | sed -n '1,30p'

echo "== one native decode (greedy) =="
./build/qwen4-forward-test --model "$MODEL" \
  --prompt "The capital of France is" --max-tokens 2 \
  --ctx 512 --threads 8 --chunk 16 "$@"
