# Results — Qwen4 MoE decode kernels

Fill this in from the sequential GPU runs. Never mix numbers from different
harnesses, context lengths or power states.

## Environment

| item | value |
|---|---|
| date / window | |
| machine | Apple M5 Pro, 20 GPU cores, 64 GB unified |
| macOS / Metal | 27.2.1 / Metal 4 |
| model | unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL |
| llama.cpp | v1.1.0 @ 171527522610996f5f0acf12334e185156ca8f44 |
| power | AC |
| idle GPU samples | |
| competing processes | |

## Standalone kernels (`bench_moe_decode --data testdata --iters 500`)

| kernel | median µs | bytes | GB/s |
|---|---:|---:|---:|
| router (1 threadgroup) | | 2.1 MB | |
| gate/up/swiglu | | 9.4 MB | |
| down + weighted sum | | 5.8 MB | |
| experts total | | 15.2 MB | |

Projected MoE-only time for 40 layers: ____ ms → ____ tok/s ceiling.

## End-to-end A/B (`llama-bench -p 512 -n 128 -r 5`)

| round | build | pp512 tok/s | tg128 tok/s | RSS GB | notes |
|---|---|---:|---:|---:|---|
| 1 | control | | | | |
| 1 | fused | | | | |
| 1 | control | | | | |
| 2 | control | | | | |
| 2 | fused | | | | |
| 2 | control | | | | |
| 3 | control | | | | |
| 3 | fused | | | | |
| 3 | control | | | | |

Verdict: accept / reject. Reason:

## Correctness gates

| gate | result |
|---|---|
| `test_moe_decode --data testdata` | |
| greedy 100 tokens, 3 prompts vs control | |
| needle @ 50% context | |
| needle @ 100% context | |
| concurrent soak | |
