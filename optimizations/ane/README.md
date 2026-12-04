# Neural Engine experiment for Qwen4 prefill

[Splash’s implementation](https://github.com/incoai/splash/blob/main/docs/internals.md#neural-engine-prefill) accelerates dense FFN prefill. It splits intermediate channels between the GPU and ANE, computes against shared IOSurfaces, and overlaps the ANE’s FFN work with the other chunk’s GPU mixer. It measures the split at startup and keeps GPU-only execution when the split is too slow. Splash’s published split leaves MoE, attention and decode on the GPU. Its 27B dense result cannot predict a gain on Qwen4’s routed experts.

Qwen4 has one shared expert in every decoder block. Its gate, up and down weights are Q8_0 at layer 0. The three projections form a fixed graph for a block of prompt rows. The probe reads these matrices from the local pinned GGUF, dequantizes them to FP16, and compiles SiLU and the three projections as one Core ML program. It compares CPU, CPU/GPU and CPU/ANE placement with `MLComputePlan`, and times blocking calls including input/output handling. It compares the first two output rows against a NumPy FP32 calculation with the same dequantized weights. [Apple’s compute plan API](https://developer.apple.com/documentation/coreml/mlcomputeplan) · [Apple’s CPU/ANE option](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine)

From the repository root, with the full model downloaded and the GPU idle:

```sh
uv venv --python 3.11 .build/ane-venv
uv pip install --python .build/ane-venv/bin/python coremltools==9.0 numpy==2.4.6
.build/ane-venv/bin/python optimizations/ane/shared_expert_probe.py
```

A serving prototype would enqueue the shared expert while the GPU processes the routed experts for the same ready rows, then join both before the residual update. The larger fixed Q8_0 QKV/gate projections are another candidate if profiling shows their result transfer fits inside the overlap window. The shared expert is only about 0.25 GFLOPs per token over 40 layers, roughly 4.5% of modeled linear prefill work. Even zero elapsed time for that branch would yield about 1.05× from its compute alone under that model. The short, irregular routed-expert batches and decode remain better baseline candidates for Metal.

Measure the full overlap and join against native Metal before integrating. The evaluation should include first call after an idle interval, memory from loaded Core ML programs, enough context to hold both chunk buffers, and a check that the changed arithmetic preserves target output quality.

## Measured on this MacBook Pro

| Prompt rows | CPU median | Core ML GPU median | Core ML ANE median | GPU / ANE |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.297 ms | 0.582 ms | 0.230 ms | 2.53× |
| 512 | 1.084 ms | 1.487 ms | 0.564 ms | 2.64× |
| 1,024 | 2.100 ms | 1.877 ms | 0.946 ms | 1.98× |
| 2,048 | 4.222 ms | 3.260 ms | 1.732 ms | 1.88× |

Each value is the median of nine blocking predictions following two calls. Core ML's compute plan assigned the three linear projections, SiLU, multiply and both casts to the Neural Engine in the CPU/ANE run. At 2,048 rows the first ANE prediction took 4.382 ms. Lifetimes here only cover one model per shape and execution mode.

At the sampled rows the ANE's relative L2 output error was 5.32% from the FP32 calculation. The Core ML GPU's was 0.035%. Serving keeps the GPU path. Before deployment, compare the proposed overlap with the existing custom Metal kernels and verify logits and long-context retrieval across a corpus. The complete per-shape results and planned device placement are in [ane-shared-expert.json](../../results/ane-shared-expert.json).
