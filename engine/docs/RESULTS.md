# Measured results

All numbers are from this machine: Apple M5 Pro, 64 GiB, macOS 27.2.1,
AC power, no other model server running. CPU-only unless stated. Model:
`ud-q4_k_xl` split (36.24 GB). The Metal plug-in was loaded and its pipelines
compiled, but GPU numbers are intentionally absent: GPU experiments are
serialized by the coordinator.

## Load and metadata

| item | value |
|---|---:|
| `qwen4-inspect` header parse | 0.13 s |
| mmap/tensor map | 33.74 GiB, 912 tensors |
| tokenizer load | 0.023 s |
| tokenizer conformance | 3/3 cases pass (48 ASCII+markers, code, CJK) |

## Native decode, CPU

8 threads, ctx 512, `--chunk 1`, greedy, warm page cache:

| config | prefill (1-5 tokens) | decode |
|---|---:|---:|
| fully native scalar (no ggml kernel dylib) | 2.3 s / token | 1.61-1.80 s/token |
| + ggml Q4_K/Q5_K/Q6_K/Q8_0 dot kernels | 1.13-1.68 s for 1-5 tokens (3.0-3.4 tok/s) | 0.46-0.50 s/token (2.0-2.2 tok/s) |

Chat smoke, 30-token templated prompt, ctx 1024, chunk 16:

```
prefill 19.1 s (1.57 tok/s), 2 decode tokens 3.49 s
output: "Hello!" (finish=stop)
```

The 19.1 s figure is the first touch of the full weight set / PLE table; the
same 5-token direct prompt after warm-up is 1.5-1.7 s.

## Per-op profile (T=1 decode, ctx 512, 8 threads)

```
profile T=1: ple 5.4  hc 56.3  gdn 124.7  qsa 32.6  moe 171.7  head 71.9 ms
```

Total 462.6 ms. `head` is the HC head mixer plus the 417 MB Q6_K LM head
(~52 ms of it is bandwidth-bound at about 100 GB/s). `moe` is the 8-expert
routed block for 40 layers. `gdn` is 30 delta-rule layers, dominated by the
scalar 128x128 state update.

## Matmul microbench (ggml kernel path)

| tensor | type | T | time | GFLOP/s |
|---|---|---:|---:|---:|
| `ffn_gate_exps` expert 0 | Q4_K | 1 | 0.099 ms | 21 |
| `ffn_up_exps` expert 0 | Q4_K | 1 | 0.099 ms | 21 |
| `ffn_down_exps` expert 0 | Q5_K | 1 | 0.175 ms | 12 |
| `attn_qkv_gate` | Q8_0 | 1 | 1.84 ms | 27 |
| `attn_q` | Q8_0 | 1 | 1.10 ms | 30 |
| `output` | Q6_K | 1 | 52.3 ms | 19 |
| `ple_key` | BF16 | 1 | 3.95 ms | 8.5 |

Before the ggml kernel dylib: Q8_0 `attn_qkv_gate` was 8.5 ms and `output`
218 ms. The Q6_K LM head is the one op already at memory bandwidth; the rest
are compute-limited and are the target for the Metal plug-in.

## Correctness

| gate | result |
|---|---|
| tokenizer golden ids (ASCII, code, CJK) | PASS |
| chat render vs llama.cpp Jinja (`enable_thinking=false`) | byte-identical |
| `Hello` next-token logits vs llama.cpp oracle | top-10 ranking identical, max delta 0.14 |
| `The capital of France is` greedy 8 tokens | identical text: ` Paris. The capital of France is not` |
| `def fibonacci(n):` greedy 8 tokens | identical text after the newline |
| `北京是中国的` greedy 5 tokens | diverges at a near-tie (18.04 vs 18.58) |
| HTTP non-stream, stream, completions | all returned valid OpenAI payloads |

## Metal plug-in validation

Q8_0, Q4_K, Q5_K and Q6_K matvec each matched the scalar reference on 257 real
checkpoint rows and two input vectors. The largest absolute difference was
2.32e-6. Sequential end-to-end smoke, recorded in
`results/native-metal-smoke.log`:

```
backend: cpu+ggml-kernels+metal-plugin, threads: 8
prompt tokens: 31
output: hello
prefill 5221.9 ms (5.9 tok/s), decode 467.0 ms for 1 token, total 5.7 s
```

A subsequent 40-token prompt generated the same 16-token continuation with both native backends. CPU/ggml took 6.32 s for prefill and 5.51 s for decode (2.91 tok/s). The Metal plug-in took 6.17 s and 4.02 s (3.98 tok/s). These are single smoke measurements. The plug-in accepts up to four rows in one call. Larger prefill matmuls use the CPU.

## Contiguous row scheduling

Six greedy continuation prompts, eight CPU threads, warm weight pages and the
same GGUF and ggml kernels in a control, candidate, control run.

| Configuration | Decode forward tok/s | Median short prefill | Greedy matches |
| --- | ---: | ---: | ---: |
| Per-row scheduler, first control | 2.63 | 1.44 s | 6/6 |
| Contiguous row claims | 8.79 | 0.414 s | 6/6 |
| Per-row scheduler, second control | 2.63 | 1.46 s | 6/6 |

Decode throughput uses the summed model-stage profile and excludes sampling
and HTTP overhead. The profile with row claims averaged 72 ms in MoE and
114 ms across all measured model stages.

The opt-in Metal Q8_0 prompt kernel reused each weight across four tokens and
passed a 513-row, nine-token real-shard check at 1.62e-7 absolute error.
Median prefill across six 16–20 token prompts was 1.77 s with the kernel and
1.62–1.63 s in the controls. Five of six greedy responses matched. The prompt
kernel stays off by default.

## Routed expert fusion

On CPU, the eight experts share one Q8_K input quantization and two parallel
jobs cover the gate/up and down projections. Eight worker threads gave
15.51–15.65 forward tok/s versus 8.61–8.64 with separate projections. Twelve
workers reached 14.27 tok/s. All six greedy texts and printed top-five logits
matched. The standalone launcher selects eight threads and the CPU path uses
fusion when the required ggml kernels and tensor layouts are available. Set
`QWEN4_CPU_ROUTED_MOE=0` to reproduce the separate projections.

With `QWEN4_METAL_ROUTED_MOE=1`, the plug-in dispatches a fused gate/up kernel
followed by weighted down projections in a single command buffer. The kernel
matched separate Metal matvecs on three checkpoint layouts with maximum
absolute error of 4.7e-8. Its median forward throughput was 3.51 tok/s versus
3.63–3.71 in matched Metal controls. Mapping the full expert tensors also
increased memory recorded by the guard. The extension stays opt-in.

## GDN recurrence

Processing independent value heads in parallel on single-token CPU forwards
raised median throughput to 17.60 tok/s, versus 15.27–15.32 tok/s in adjacent
controls with fused CPU experts. The GDN stage averaged 12.7 ms, down from
20.7–20.8 ms. All six greedy texts and printed top-five logits still matched.
Set `QWEN4_CPU_PARALLEL_GDN=0` to reproduce the serial control.

## Hyper-connection mixing

Fusing the Q8_0 up-projection, sigmoid and stream reduction lowered mean HC
time from 14.19–14.31 ms to 11.86 ms. Median forward throughput rose from
17.35–17.41 to 18.25 tok/s, with matching greedy texts and printed top-five
logits on all six prompts. The fused operation is enabled for supported
single-token CPU forwards. Set `QWEN4_CPU_FUSED_HC=0` for the control.

The default launcher served six 32-token streams at a median 18.49 tok/s
and 1.96 s to first text. Each stream matched its non-streaming response.
This check used the default 16,384-token context and eight worker threads.

## Not yet measured

* Sustained Metal plug-in end-to-end throughput.
* Concurrent sequences / KV pool soak.
* Long-context retrieval (16k-1M).
* MTP speculative decoding (not implemented).
