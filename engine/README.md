# Qwen4 native engine

A from-scratch inference runtime for `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`)
on Apple Silicon, targeting the `qwen4exp` architecture. The engine owns GGUF
split-shard addressing, tokenization/chat rendering, hybrid KV/state, chunked
prefill, sampling, and the loopback OpenAI server.

```
engine/
  include/qwen4/      public headers (GGUF, tokenizer, model, engine, kernel ABI)
  src/                native loader, executor, scheduler primitives, HTTP server
  tools/              inspect, forward smoke test, matmul bench, reference oracle
  scripts/            build / inspect / serve / smoke / bench
  tests/              tokenizer conformance
```

## Status

| item | state |
|---|---|
| architecture detection | `qwen4exp`, verified from shard 1 metadata |
| loader (split GGUF v3, mmap) | works, 912 tensors mapped, 33.74 GiB |
| tokenizer (GPT-2 BPE, Qwen4 pre) | matches reference ids on ASCII/CJK/code/emoji tests |
| chat template | text/tool Qwen4 format, verified against llama.cpp Jinja render |
| Qwen4 forward pass | native; matches llama.cpp greedy text on English prompts |
| prefill | chunked, batched linear projections; state updated per token |
| decode | ~2.0 tok/s CPU (8 threads, warm, ctx 512) |
| KV/state | GDN recurrent + conv, QSA K/V, indexer raw/pooled, PLE conv |
| OpenAI API | `/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE, `/health` |
| Metal plug-in | ABI + loader; opt-in, dylib loads and passed a coordinator end-to-end smoke (31 tokens, `hello`) |
| MTP speculative decoding | not implemented in this revision |
| prefix/state snapshot cache | not implemented in this revision |

## Model facts (measured, not assumed)

* Architecture string in the GGUF is **`qwen4exp`**, not `qwen3moe`/a renamed
  alias. `general.name = Qwen4-35B-A3B`.
* 41 blocks: 40 trunk + 1 MTP. Pattern is 3 Gated DeltaNet layers followed by
  1 Qwen Sparse Attention layer, repeated 10 times.
* Hidden 2048, vocab 248320, 256 experts top-8, expert FFN 512, shared expert
  512, 4 hyper-connection streams with low-rank 256.
* QSA: 16 Q heads, 2 KV heads, head dim 256, RoPE dim 64, 10M base, indexer
  4 heads x 128, pool ratio 4, budget 2048 tokens (512 pools).
* GDN: 16 K/QK heads, 32 V heads, head dim 128, conv kernel 4, state 128.
* PLE/Engram: layer 1, trigram, 16 heads x 128 dim, table
  `per_layer_token_embd.weight` `[128, 160003584]` IQ4_NL (11.52 GB, shard 2).
* Shards: 24.72 GB + 11.52 GB = 36.24 GB. Both were present for the runs below.

**Irreducible backend fact:** the installed Homebrew llama.cpp (`1.1.0`,
build 12774, commit `171527522`) contains the `qwen4exp` graph but its tokenizer
does not know `tokenizer.ggml.pre = "qwen4"` and refuses to load the model.
The pinned Unsloth source at `~/.unsloth/llama.cpp` (`6f4cc4d`, b11985) has the
same gap. A 5-byte patch of a *clone* (`qwen4` -> `qwen2`, same length) lets it
load for oracle comparisons; see `tools/ref_logits.cpp` and `docs/MODEL_FACTS.md`.
The engine does not need that patch.

## Build

```sh
cd engine
./scripts/build.sh
```

Requirements: CMake >= 3.20, Ninja, AppleClang (C++20), macOS SDK (ICU for the
pre-tokenizer), and the model. The build links Accelerate, Foundation, Metal,
and `libdl`; it does not link llama.cpp.

## Run

```sh
./scripts/inspect.sh
./scripts/smoke.sh                 # CPU reference/ggml kernels, 2 tokens
./scripts/serve.sh                 # http://127.0.0.1:8080 (CPU + ggml kernels)
QWEN4_METAL=1 ./scripts/serve.sh    # opt-in Metal plug-in
./scripts/metal_smoke.sh           # one sequential Metal chat smoke
QWEN4_BENCH_METAL=1 ./scripts/bench.sh   # GPU path, run only when the machine is idle
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say hello."}],
       "max_tokens":32,"temperature":0,"enable_thinking":false}'
```

Streaming (`"stream":true`) emits OpenAI SSE chunks. `reasoning_content` is
split at ` response`; tool calls are parsed from the Qwen `<tool_call>` XML.

## What is custom, and what is reused

Custom, implemented here:

* GGUF v3 split-shard reader (`src/gguf.cpp`); no llama.cpp loader.
* Qwen4 BPE pre-tokenizer and byte-level BPE (`src/tokenizer.cpp`), validated
  against reference ids.
* Qwen4 chat/tool renderer (`src/chat.cpp`).
* `qwen4exp` forward graph, including GDN delta rule, QSA pooled-indexer top-k
  attention, hyper-connections, PLE/Engram hash gather and dilated conv, MoE
  routing/shared expert, final HC head (`src/engine.cpp`).
* Hybrid sequence state, chunked prefill, sampling, queueing, HTTP/SSE server.
* Kernel plug-in ABI and dynamic loader (`include/qwen4/kernel_api.h`).

Reused low-level kernels, stated explicitly:

* The **optional** fast CPU path calls ggml's exported quantized dot primitives
  (`quantize_row_q8_K`, `ggml_vec_dot_q4_K_q8_K`, `q5_K`, `q6_K`, `q8_0`) from
  the installed Homebrew CPU backend dylib, via `dlopen`. This is a kernel-level
  dependency, not a graph runtime; if it is missing, the fully native scalar
  path is used. It is roughly 3-4x faster at decode.
* The optional Metal path loads a dylib that exports the ABI in
  `kernel_api.h`. It is **opt-in** (`--metal` / `--metal-lib` / `QWEN4_METAL=1`)
  because the remainder of the graph still runs on the CPU. It accelerates Q8_0/Q4_K/Q5_K/Q6_K matmuls for up to 4 tokens; anything it
  declines falls through to the CPU path. The server prints which backend is
  active.
* The **reference oracle** `tools/ref_logits.cpp` links libllama. It is only a
  validation tool, never used by the server.

The standalone server owns the model graph, sequence state and serving runtime. The pinned upstream llama.cpp build b12973 also supports the released Qwen4 tokenizer and acts as this project’s performance reference.

## Current limitations

* No MTP speculative decoding. The MTP block is present in shard 1 but this
  revision stops at the 40-layer trunk.
* One generation at a time (global lock). HTTP connections are concurrent but
  decode is serialized. `--max-seqs` is advertised, not yet a batching pool.
* Default context 16384. QSA K/V is f32: 40 KiB/token + 5 KiB/token indexer,
  ~720 MiB per 16k sequence, plus 63 MiB recurrent state. 1M context does not
  fit in 64 GiB with this layout (about 45 GiB for one sequence).
* CPU decode is the fallback. The dominant costs are routed MoE (~172 ms/token),
  GDN recurrence (~125 ms), HC (~56 ms), LM head (~72 ms) at ctx 512.
* Numerical equivalence is close but not bitwise: logits are within ~0.1-0.5 of
  the llama.cpp oracle and near-ties can flip. English greedy continuations
  matched exactly for the tested prompts; Chinese diverged on a near-tie.

See `docs/RESULTS.md` for the measured table and `docs/ARCHITECTURE.md` for
the graph/state layout.
