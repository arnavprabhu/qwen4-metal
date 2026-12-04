# Routed-expert kernel results

Apple M5 Pro with 20 GPU cores, 64 GiB unified memory, macOS 27.2.1 and AC power. Model `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL. GPU tests ran serially on 2026-12-03 around 21:29 CST.

| Real layer 0 fixture | Result |
| --- | ---: |
| Router IDs vs scalar reference | 8/8 exact |
| Router weight maximum absolute error | 1.79e-7 |
| Routed expert output maximum absolute error | 1.13e-6 |
| F32 output values within combined error tolerance | 2,048/2,048 |
| Router median, 500 iterations | 73.83 µs |
| Fused expert pair median, 500 iterations | 55.00 µs |
| Expert weights streamed per layer | 15.2 MB |
| Implied expert kernel bandwidth | 276.4 GB/s |

The end-to-end experiment used the rebased patch at upstream commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, the same local executable on both sides, one 8,192-token slot and no MTP. The fused graph matches layers 0–15, which are the 16 blocks with the exact Q4_K/Q4_K/Q5_K tensor layout. The scope is single-token decode.

| Round | Decode median tok/s | PP512 tok/s | PP2048 tok/s |
| --- | ---: | ---: | ---: |
| Control | 58.42 | 1,304.64 | 1,295.99 |
| Fused | 58.73 | 1,297.32 | 1,311.40 |
| Control | 58.49 | 1,306.44 | 1,295.68 |

All six direct completions and six streamed chat completions matched the first control's greedy output. The measured 0.4–0.5% decode gain is within run-to-run variance. The fused graph stays opt-in. The original integration attempt failed with an unregistered Metal pipeline. The active patch registers the library and compiles each pipeline before encoding.
