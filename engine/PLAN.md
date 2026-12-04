# Engine work log

## 2026-12-03

* Opened both shards. Metadata: `general.architecture=qwen4exp`, 41 blocks,
  40 trunk + 1 MTP, 36.24 GB. Not an alias.
* Confirmed installed llama.cpp b12774 has the qwen4exp graph but rejects
  `tokenizer.ggml.pre="qwen4"`. Pinned Unsloth b11985 source has the same gap.
  Reported as the irreducible backend fact.
* Built a native GGUF v3 split reader, Qwen4 BPE tokenizer, and Qwen4 chat/tool
  renderer. Tokenizer matches the reference on ASCII/CJK/code/emoji; chat
  render matches llama.cpp's Jinja output byte-for-byte for the text path.
* Implemented the full `qwen4exp` forward pass: HC, GDN, QSA with pooled
  indexer, PLE, MoE + shared expert, final HC head. Validated against a
  patched-clone llama.cpp oracle:
  - `Hello`: top-10 logits identical ranking, max delta 0.14.
  - English greedy continuations identical for 8-12 tokens.
  - CJK diverges only on a near-tie.
* Added chunked prefill (linear projections batched, state per token), hybrid
  sequence state, sampling, UTF-8-safe streaming, OpenAI HTTP server.
* Added a kernel ABI (`QWEN4_KERNEL_ABI_VERSION=1`) and loader. The current
  `optimizations/native-metal` dylib loads and reports
  `M5 Pro Metal quantized rows`; GPU runs are left to the coordinator.
* Added an optional ggml CPU kernel dylib path. Decode improved from
  1.6-1.8 s/token to 0.46-0.50 s/token; Q8_0 matmul 4.7x, Q4/Q5/Q6 4x.
* Added a native NEON F16/BF16 matmul for the PLE projections (21M MAC in
  ~5 ms instead of scalar).

## Next, in payoff order

1. **Metal `matmul_q` end-to-end**: the plug-in is wired. Run the sequential
   GPU A/B (`scripts/bench.sh` with `QWEN4_BENCH_METAL=1`) when idle.
2. **GDN state NEON/GPU**: 125 ms/token, 27% of decode. A tiled 128x128
   delta-rule kernel or a Metal `gdn_step` should cut most of it.
3. **MoE dispatch overhead**: 172 ms/token. The per-expert matmul path wakes
   the pool 960 times/token. A grouped MoE entry point (the `moe_expert` ABI
   slot) or a Metal fused router+experts block is the next lever.
4. **HC batching**: 56 ms/token across 80 mixers; fuse norm + down + up + gate
   or run the two mixers of a layer together.
5. **MTP speculative decoding**: block 40 is loaded in the file; implement the
   draft/verify loop with the existing `nextn.*` tensors. Expected 1.5-2x on
   repetitive/code output, not on free prose.
6. **f16 QSA KV + prefix snapshots**: unlocks >16k context and multi-turn
   reuse; currently 40 KiB/token f32.
7. **Continuous batching**: one generation at a time today. The state layout
   already supports independent sequences; the missing piece is per-step
   interleaving and a KV budget.
