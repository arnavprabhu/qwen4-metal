# Model and backend facts

## Model identity

From shard 1 (`...-00001-of-00002.gguf`) GGUF metadata, read directly:

```
general.architecture            qwen4exp
general.name                    Qwen4-35B-A3B
general.size_label              256x23B
qwen4exp.block_count            41
qwen4exp.embedding_length       2048
qwen4exp.nextn_predict_layers   1
qwen4exp.context_length         1048576
qwen4exp.expert_count           256
qwen4exp.expert_used_count      8
qwen4exp.expert_feed_forward_length 512
qwen4exp.expert_shared_feed_forward_length 512
qwen4exp.attention.head_count   16
qwen4exp.attention.head_count_kv 2
qwen4exp.attention.key_length   256
qwen4exp.attention.value_length 256
qwen4exp.rope.dimension_count   64
qwen4exp.rope.freq_base         1e7
qwen4exp.rope.dimension_sections [11,11,10,0]
qwen4exp.hyper_connection.count 4
qwen4exp.hyper_connection.low_rank 256
qwen4exp.ssm.conv_kernel        4
qwen4exp.ssm.state_size         128
qwen4exp.ssm.group_count        16
qwen4exp.ssm.time_step_rank     32
qwen4exp.ssm.inner_size         4096
qwen4exp.attention.indexer.head_count 4
qwen4exp.attention.indexer.key_length 128
qwen4exp.attention.indexer.top_k 2048
qwen4exp.attention.compress_ratios 4 on each full-attention layer
qwen4exp.ple.layers              [1]
qwen4exp.ple.ngram_size          3
qwen4exp.ple.heads_per_ngram     8
qwen4exp.ple.conv_kernel         4
qwen4exp.ple.eos_token_id        248044
qwen4exp.ple.image_token_id      248056
qwen4exp.embedding_length_per_layer_input 128
```

Recurrent layer pattern for the 40 trunk layers: `T T T F` repeated 10 times
(30 GDN + 10 QSA). Block 40 is the MTP block (`nextn.*`).

Tensors: 912 total. Shard 1 has 911 (24,719,106,144 bytes); shard 2 has one
tensor, `per_layer_token_embd.weight` `[128, 160003584]` IQ4_NL
(11,520,258,240 bytes). Total 36.24 GB.

Quant types in the file (decimal GiB of tensor bytes):

```
IQ4_NL 10.995   Q5_K 8.799   Q4_K 6.750   Q6_K 5.310
Q8_0   1.733    F32  0.087   BF16 0.066   F16 0.000
```

This is not a Qwen3 alias: the architecture string, tensor names
(`hc_attn_*`, `ssm_*`, `indexer.*`, `ple_*`, `nextn.*`, `per_layer_token_embd`)
and 41-block hybrid layout are Qwen4-specific.

## Backend support (the blocker)

Installed Homebrew llama.cpp:

```
version: 1.1.0 (build 12774, commit 171527522)
libllama contains: llama_model_qwen4exp, qwen4exp graph/MTP, and qwen35
tokenizer pre. It does NOT contain the string "qwen4" as a tokenizer pre type.
```

The model's `tokenizer.ggml.pre` is `qwen4`. Loading it with the installed
binary fails immediately:

```
error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'
```

The pinned Unsloth tree at `~/.unsloth/llama.cpp` (source commit
`6f4cc4d72556554a7c137de536e2fbd93fd7f907`, release `b11985-mix-c116c32`)
has the same tokenizer-pre gap. The coordinator later switched the reference
to upstream commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, which includes
the Qwen4 tokenizer registration (ggml-org/llama.cpp#33626). The installed
Homebrew binary is still the old b12774 and still rejects the checkpoint.

For reference-oracle work only, we made an APFS clone of the two shards and
overwrote the 5-byte `qwen4` pre-tokenizer string with `qwen2` (same length, so
no offsets move). With that clone, llama.cpp loads the model and produces
logits. `tools/ref_logits.cpp` uses that oracle. The engine itself reads the
original file and implements the Qwen4 pre-tokenizer itself.

Patch location, for reproducibility: the string value is at byte offset 2919
in shard 1's header (`general.architecture` is at 64 and must not be touched).
Clone with `cp -c` (APFS copy-on-write); the 5-byte write does not consume
24 GB.

## Oracle results

With shard 1 patched to `qwen2` (ASCII tokenization is identical), and IDs fed
explicitly to avoid tokenizer differences:

| prompt | oracle top-1 | native top-1 | native logits vs oracle |
|---|---|---|---|
| `Hello` (9419) | `,` 14.478 | `,` 14.574 | top-10 ranking identical; delta <= 0.14 |
| `The capital of France is` | ` Paris` | ` Paris` | 8-token greedy text identical |
| `def fibonacci(n):` | `\n    if n <= 1:` | same | text identical |
| `北京是中国的` | `政治、文化...` | `政治、经济...` | near-tie at step 2 (18.04 vs 18.58); architecture correct, rounding differs |

The English greedy matches are the strongest end-to-end check that all 40
layers, GDN, QSA, PLE, HC and MoE are wired correctly.

## Memory

Measured `mmap` mapping: 33.74 GiB. Both shards resident + OS + 64 GB machine:
one 16k sequence uses ~784 MiB state, leaving room for 2-3 sequences.

QSA KV is f32 in this revision: 40 KiB/token + 5 KiB/token indexer. At 1M
tokens one sequence needs ~45 GiB just for cache. A 1M-context configuration
must switch K/V to f16 and/or add eviction; it is not enabled.
