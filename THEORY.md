# Hardware ceilings

Apple lists 307 GB/s peak unified-memory bandwidth for M5 Pro. The model card lists 40 decoder blocks, with 30 Gated DeltaNet layers and 10 sparse attention layers. The MoE router selects 8 of 256 routed experts per token in addition to the shared expert. The Engram table is random-access and the MTP block is optional. Compute the decode traffic from tensor metadata and charge only the rows that are actually looked up. Sparse attention still needs to scan the block index at growing context lengths.

The measured copy and GEMM bandwidth and exact tensor accounting are recorded below when available.

[Apple technical specifications](https://support.apple.com/en-us/126318) · [Pinned Unsloth model card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3)

## Measured host and checkpoint

A 512 MiB Metal blit in both directions reached **274.85 GB/s** counting reads and writes, from nine timed samples after one warmup. MPS GEMM reached **31.12 TFLOPS** FP16 at 4096³ and **29.64 TFLOPS** at 8192³. The Metal working-set recommendation was 55,662,788,608 bytes (51.84 GiB). The benchmark budgets 50 GiB using a conservative sum of server RSS and the change in system GPU residency, which may count shared pages twice.

| Decode traffic model | Bytes per target step |
| --- | ---: |
| Dense weights including shared experts, hyper-connections, Engram projections, and norms | 2,020,020,736 |
| Routed expert rows, 21,390,950,400 bytes × 8/256 | 668,467,200 |
| Full Q6_K LM head | 417,177,600 |
| One IQ4_NL embedding row and 16 IQ4_NL Engram rows | 2,304 |
| 30 GDN states × 32 heads × 128 × 128 × 4 bytes × 2 for read and write | 125,829,120 |
| F16 K and V read for 2,048 selected tokens across 10 layers | 41,943,040 |
| F32 pooled index scan over 8,192 tokens, block size 4 | 10,485,760 |
| **Total at 8,192 tokens** | **3,283,925,760** |

These estimates charge full streaming weight traffic and one read of selected KV. Actual traffic depends on cache reuse, implementation and extra intermediate buffers. The corresponding no-speculation estimate is **83.7 tok/s** at measured blit traffic and **93.5 tok/s** at Apple’s spec. The modeled first decode step alone takes about 12 ms at measured traffic, before tokenization, prefill, dispatch and sampling. MTP adds its own forward pass and applies verification to several tokens per step. Its throughput depends on acceptance and expert overlap.

An experimental Q4-dense checkpoint reduces the streamed weight estimate by 861 MB per target step by re-quantizing 360 Q8_0 projections. Using Q4_0 for the shared target/draft vocabulary projection removes a further 131 MB per target step and per draft proposal. The corresponding no-speculation bounds are about 113 and 120 tok/s at measured blit bandwidth. Both variants change the target model’s numerical output.

The base prefill makes roughly 2 × (1.808B dense tensor entries + 1.007B active routed entries) FLOPs per token, before attention, recurrence and the single response projection. Adding causal attention, indexing and GDN work and assuming 50% of the 8192³ GEMM rate gives optimistic prefill estimates of about 2,570 tok/s at 512 tokens, 2,510 at 2,048 and 2,440 at 8,192. Small MoE groups, quantized weights and GPU dispatch reduce realized throughput.

An F16 KV pair consumes 20,480 B/tok across the ten attention layers before the index cache, recurrent state and work buffers. With this backend's two F32 128-element index rows per cell that adds up to 10,240 B/tok across all ten layers. Raw state remains resident even though each step reads only the selected KV region. At 1,048,576 tokens the K/V estimate alone is 20 GiB and the index estimate is another 10 GiB, which makes the backend's full-context memory behavior a separate qualification target.

## RadixArk DFlash2

The five-layer BF16 draft stores 790 MB of tensors. Its predecessor selector table has 127 MB of rows and only reads the rows indexed by preceding tokens. Budget about 663 MB per proposal block for the other tensors and up to 10 MiB for a full 2,048-position draft KV window. For four verified rows with independent routing, the active fraction of each target expert tensor is `1 − (248/256)^4`, or about 2.55 GB of routed target weights. Adding shared target weights, the vocabulary projection, recurrent traffic and a draft block gives roughly 5.8 GB per cycle. At 274.85 GB/s, this is about 47 cycles/s or 189 tok/s if a cycle emits four tokens. Expert overlap, smaller verification windows and the realized acceptance length move that estimate. It omits activation traffic, synchronization and dequantization overhead.
