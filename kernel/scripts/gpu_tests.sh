#!/bin/sh
# Sequential GPU checks for the Qwen4 MoE kernels.
# Run only when no model server, benchmark or download is active.
set -e
cd "$(dirname "$0")/.."

echo "GPU utilisation samples (expect 0-15% with no engine process):"
for i in 1 2 3; do
  ioreg -r -d 2 -c IOAccelerator 2>/dev/null | grep -o '"Device Utilization %"=[0-9]*' | head -1
  sleep 0.3
done

echo
echo "== correctness (one tiny dispatch per kernel) =="
./build/test_moe_decode --data testdata

echo
echo "== microbenchmark =="
./build/bench_moe_decode --data testdata --iters 500
