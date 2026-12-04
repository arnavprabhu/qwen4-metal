# Kernel plug-in ABI

Header: `include/qwen4/kernel_api.h` (version `QWEN4_KERNEL_ABI_VERSION = 1`).

A dylib must export:

```c
const qwen4_kernel_api * qwen4_get_kernel_api(void);
```

The engine loads it from `--metal-lib`, `QWEN4_METAL_LIB`, or the first existing
path among `build/`, `kernel/build/`, `optimizations/native-metal/build/`.
Every function may return non-zero; the engine then falls back to the CPU
kernel for that call. Calls can arrive concurrently.

## Entry points

| function | contract |
|---|---|
| `init` | create device/queue/pipelines. `metallib` may be NULL, in which case the plug-in may resolve a library next to its dylib. |
| `destroy` | release the context. |
| `matmul_q` | `y[t,o] = sum_i x[t,i] * W[o,i]`, W row-major in the given ggml type. This is the dominant primitive (dense + MoE expert rows, LM head). |
| `gdn_step` | one delta-rule step; state layout `M[j][i]` per V head, `state[h*dim*dim + j*dim + i]`. |
| `hc_mix` | hyper-connection mixer for T rows; merged down+inject matrix is `[hc*n_embd, hc_lr+hc]`. |
| `qsa_attend` | dense GQA over an explicit cell list (the engine has already applied the indexer mask). |
| `moe_expert` | grouped expert FFN for one expert; `out` is accumulated by the caller with the router weight. |

Supported ggml types for `matmul_q`: F32 (0), F16 (1), BF16 (30), Q8_0 (8),
Q4_K (12), Q5_K (13), Q6_K (14), IQ4_NL (20). The engine's CPU path implements
all of these; a plug-in may implement a subset.

## Current implementation

`optimizations/native-metal/` implements `matmul_q` for Q8_0/Q4_K/Q5_K/Q6_K
with 1..4 tokens and `n_in/n_out` >= 256. It loads `matvec.metallib` next to
`libqwen4-kernels.dylib` and caches page-aligned `MTLBuffer` views of the mmap'd
weights. Anything outside those limits (most prefill chunks, F16/BF16, F32
router, HC low-rank 256x8192 when n_in < 256) falls through to the CPU path.

`kernel/` contains a separate, lower-level MoE decode C ABI
(`moe_decode.h`) and a llama.cpp `GGML_OP_MOE_DECODE` patch. It is not the same
ABI as this engine, but the arithmetic is the same. Bridging it requires a
thin adapter in the plug-in, not an engine change.

## Adding a kernel

1. Implement the entry point in the plug-in and keep the CPU result as fallback.
2. Verify against `qwen4-bench-matmul` (checksums) and the reference oracle
   (`tools/ref_logits.cpp`) for one prompt.
3. Run the engine with `--metal-lib <path>` and compare greedy output with the
   CPU-only build. Do not enable it by default until both match.
4. Keep device buffers in shared/page-aligned storage for zero-copy weight
   views; the engine passes pointers into mmap'd GGUF data.
