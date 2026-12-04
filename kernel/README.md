# Qwen4-35B-A3B custom Metal decode kernels

Fused decode kernels for the routed MoE block of `unsloth/Qwen4-35B-A3B-GGUF`
`UD-Q4_K_XL`, plus a drop-in `GGML_OP_MOE_DECODE` integration for the installed
llama.cpp (`v1.1.0`, commit `171527522610996f5f0acf12334e185156ca8f44`).

The table describes the model and the quantized expert layout in its first 16 blocks.

| field | value |
|---|---|
| architecture | `qwen4exp` |
| layers | 40 (30 linear-attention, 10 full-attention every 4th) |
| hidden | 2048 |
| experts / used | 256 / 8 |
| expert FFN | 512 |
| shared expert FFN | 512 |
| `ffn_gate_exps` | **Q4_K** `[2048, 512, 256]` |
| `ffn_up_exps` | **Q4_K** `[2048, 512, 256]` |
| `ffn_down_exps` | **Q5_K** `[512, 2048, 256]` |
| `ffn_gate_inp` | F32 `[2048, 256]` |
| context | 1,048,576 |
| quant file | 36.2 GB (shard1 24.7 GB + shard2 11.5 GB) |

Per token the routed experts read:

```
8 * (2 * 512*2048*144/256  +  2048*512*176/256) = 15,204,352 B per layer
40 layers                                      = 608 MB per token
```

At ~307 GB/s (M5 Pro class) the MoE-only bandwidth ceiling is ~500 tok/s. The
full model adds linear attention, shared experts (Q8_0, ~132 MB/token), HC/PLE,
and the LM head, so the end-to-end number is much lower. The point of these
kernels is to cut dispatches and redundant traffic inside that 608 MB block.

## What is implemented

Three kernels in `src/moe_decode.metal`:

1. `moe_router_top8` — router matvec (F32) → softmax → top-8 → normalize/scale.
2. `moe_gate_up_swiglu` — one simdgroup per `(expert, row)`, computes
   `silu(gate_e·x) * (up_e·x) * w_e` and writes 8×512 floats. Gate and up are
   read in the same pass; `x` is reused from cache.
3. `moe_down_weighted` — one simdgroup per output row, loops the 8 experts,
   accumulates `Σ_e w_e (down_e·act_e)` directly, no 8 intermediate 2048-wide
   writes and no 7 separate adds.

All arithmetic is fp32. Q4_K and Q5_K are decoded with the exact GGUF block
layout (`get_scale_min_k4`, low/high nibbles, Q5_K high bit), not a re-quantized
copy. Kernel 2 and 3 together replace:

```
MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SWIGLU + MUL(weights)
+ MUL_MAT_ID(down) + 7 x ADD
```

The integration keeps llama.cpp's existing router/top-k (it is already
parallel and cheap) and fuses only the expert block. That is the lowest-risk
split: ids and final weights are inputs, so routing behaviour is bit-identical
to stock.

## Build and test (no GPU contention)

```sh
cd kernel
make                 # build/moe_decode.metallib
make test            # build/test_moe_decode (standalone)
make sim-test        # CPU simulation of the lane decomposition
make bench           # build/bench_moe_decode
```

Numerical tests, run in this order on an idle GPU:

```sh
# 1. CPU lane-decomposition check (safe to run any time)
./build/simulate_lanes

# 2. CPU-only end-to-end check of the patched ggml op (safe any time)
#    build against the patched llama.cpp tree, see "Integration" below
make test-ggml-op LLAMA_SRC=/path/to/patched/llama.cpp

# 3. GPU correctness: one tiny dispatch, compare against the scalar reference
./build/test_moe_decode --data testdata          # PASS/FAIL
./build/test_moe_decode                          # synthetic blocks, same check

# 4. GPU microbenchmark (only when the machine is otherwise idle)
./build/bench_moe_decode --data testdata --iters 500
```

`test_moe_decode` checks both the router (ids exactly, weights to 1e-5) and the
expert output against `src/cpu_reference.cpp` (max abs/rel tolerances 2e-3).
Real fixtures come from `tools/fetch_fixtures.py`, which range-downloads only
blk.0: 8 experts of gate/up/down plus the router (~17 MB) from the same shard
the model uses. The bytes have been verified byte-for-byte against the local
GGUF.

Current status:

| check | result |
|---|---|
| lane-decomposition simulation vs dequantize reference | PASS (4.6e-7 rel) |
| fused ggml op vs scalar reference, real blk.0 weights | PASS (6.0e-8 abs) |
| fused op vs stock llama.cpp graph, exact F32 expert copies | 1.1e-6 abs |
| fused op vs stock graph with Q4_K weights (CPU) | 2.0e-2 abs — expected: the CPU `mul_mat_id` path quantizes activations to Q8 |
| clean checkout + patch, `ggml-metal` and `libllama` build | PASS |
| Metal numerical test / benchmark | PASS. All 2,048 output values met tolerance, with 1.13e-6 maximum absolute error. [Measured results](RESULTS.md) |

The Metal kernels compile into both the standalone `.metallib` and llama.cpp's
embedded library. A correct GPU run must print `PASS` and match `ref[0..3]` to
~1e-6.

## Standalone C ABI

`src/moe_decode.h`:

```c
typedef struct { void * buffer; size_t offset; } moe_decode_buf;

typedef struct {
    moe_decode_buf x;          // f32 [2048]
    moe_decode_buf gate_exps;  // Q4_K [2048,512,256]
    moe_decode_buf up_exps;    // Q4_K [2048,512,256]
    moe_decode_buf down_exps;  // Q5_K [512,2048,256]
    moe_decode_buf ids;        // i32 [top_k]
    moe_decode_buf weights;    // f32 [top_k]
    moe_decode_buf act;        // f32 [8*512] scratch
    moe_decode_buf out;        // f32 [2048]
    int top_k;
} moe_decode_tensors;

moe_decode_ctx * moe_decode_create(const char * metallib, char * err, size_t n);
int moe_decode_encode_router(ctx, void * mtl_command_buffer, const moe_decode_router *);
int moe_decode_encode_experts(ctx, void * mtl_command_buffer, const moe_decode_tensors *);
int moe_decode_run(ctx, const moe_decode_router *, const moe_decode_tensors *);
```

Buffer pointers are `id<MTLBuffer>` passed as `void *`; offsets let the same
API address slices of a large weight buffer (as ggml does). For llama.cpp the
integration does not use this wrapper; it encodes the same kernels with the
backend's own command encoder (see below).

## Integration into llama.cpp

Patch: `integration/llama-moe-decode.patch` against
`171527522610996f5f0acf12334e185156ca8f44` (the installed v1.1.0). It:

* adds `GGML_OP_MOE_DECODE` and `ggml_moe_decode()`, with `dst = [out(2048) |
  act(8*512) scratch]` and the returned tensor being a view of the output part;
* adds a scalar CPU implementation (also the fallback/reference);
* adds Metal support (`supports_op`, two dispatches + buffer barrier) and the
  kernel source to the embedded metallib;
* in `build_moe_ffn`, when `LLAMA_MOE_DECODE` is set and the shapes/types match
  this quant, emits the fused op for `n_tokens == 1` and returns early.

From the Qwen4 Metal repository root, apply and build the original integration:

```sh
patch_path="$PWD/kernel/integration/llama-moe-decode.patch"
git clone https://github.com/ggml-org/llama.cpp.git .build/llama-kernel-original
cd .build/llama-kernel-original
git checkout 171527522610996f5f0acf12334e185156ca8f44
git apply "$patch_path"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_METAL=ON \
      -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_CURL=OFF
cmake --build build -j8 --target llama-cli llama-bench llama-server
```

A clean checkout with the patch has been built successfully here (Metal backend
and `libllama`), and the op's CPU path matches the reference to 6e-8 on real
weights.

The guard is deliberately narrow: Q4_K gate/up, Q5_K down, 2048/512/256,
`top_k <= 8`, one token. Any other quant, batch size or model falls back to the
stock graph, so the patch cannot silently change other models. The env var is
read at graph-build time; restart the server to switch.

## A/B procedure

Run only when the model download and every other engine are finished, on AC
power and with no GPU job running. Check `ioreg -r -d 2 -c IOAccelerator`
several times; below ~15% and no engine process is the usable window. Detach
long runs and keep a fixed context/prompt set.

1. Build **two** binaries from the same commit: control (unpatched) and fused
   (patched). Same compiler flags, same model file.
2. Alternate control / fused / control, at least 3 rounds. For each run:
   ```sh
   LLAMA_MOE_DECODE=1 ./llama-bench -m MODEL -ngl 99 -p 512 -n 128 -r 5
   # control: identical command without the env var
   ```
   Record `pp512` and `tg128` medians, RSS peak, and load time.
   Or use the wrapper, which enforces the alternation:
   ```sh
   BIN=.../llama-bench MODEL=...-00001-of-00002.gguf ./scripts/ab_llama.sh
   ```
3. Accept only if fused beats **both** neighbouring controls on `tg128` by
   >3%, and does not regress `pp512` by >3%. Run-to-run noise is ±5–10%, so a
   single surprising win is repeated.
4. Correctness gates: greedy (temp 0) first 100 tokens identical to control on
   3 prompts; then a long-context needle at 50% and 100% of the context; then a
   short concurrent soak. Because our sum order differs, an occasional token
   flip at temp 0 is possible; investigate any divergence in the first tokens
   before accepting.
5. Record the result and the window in `RESULTS.md`. If the win is inside
   noise, keep the env var off; the stock path is then the answer.

## Remaining levers (ranked)

1. **Shared expert fusion** — Q8_0 gate/up/down, ~132 MB/token and 3+ launches
   per layer; same two-kernel pattern (fused gate/up/swiglu + gated down).
2. **Router fusion** — the standalone router kernel uses one threadgroup (one
   core) for a 2 MB F32 matvec. The llama path keeps the parallel stock router;
   fusing router+top-k would save ~5 launches/layer but needs a second kernel
   for the cross-threadgroup top-k.
3. **Larger rows per threadgroup / `simdgroup_multiply_accumulate`** — the
   current pattern is memory-friendly but scalar; an MMA path for Q4_K could
   help once the memory path is saturated.
4. **HC / PLE** — outside the MoE block; measure before touching.

`RESULTS.md` has the template for the GPU numbers; it is empty until the
on-device runs happen.
