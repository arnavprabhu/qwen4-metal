#!/bin/sh
# Alternating control / fused / control A/B for llama-bench.
# Run only in an idle GPU window. Does not start or stop any server.
#
#   BIN=/path/to/llama.cpp/build/bin/llama-bench \
#   MODEL=~/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
#   ROUNDS=3 ./scripts/ab_llama.sh
set -e
: "${BIN:?set BIN to llama-bench}"
: "${MODEL:?set MODEL to the first GGUF shard}"
ROUNDS=${ROUNDS:-3}
OUT=${OUT:-ab-results}
ARGS=${ARGS:--ngl 99 -p 512 -n 128 -r 5}
mkdir -p "$OUT"

echo "GPU utilisation before:"
for i in 1 2 3; do
  ioreg -r -d 2 -c IOAccelerator 2>/dev/null | grep -o '"Device Utilization %"=[0-9]*' | head -1
  sleep 0.3
done

r=1
while [ "$r" -le "$ROUNDS" ]; do
  echo "round $r: control"
  "$BIN" -m "$MODEL" $ARGS > "$OUT/r${r}-control-a.txt"
  echo "round $r: fused"
  LLAMA_MOE_DECODE=1 "$BIN" -m "$MODEL" $ARGS > "$OUT/r${r}-fused.txt"
  echo "round $r: control"
  "$BIN" -m "$MODEL" $ARGS > "$OUT/r${r}-control-b.txt"
  r=$((r + 1))
done

echo "done -> $OUT"
grep -H "tg128\|pp512" "$OUT"/*.txt || true
