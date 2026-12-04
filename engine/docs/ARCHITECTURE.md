# Architecture

## Execution model

`Engine::forward(state, tokens, logits, want_logits)` processes one sequence
chunk. There is no autograd graph and no external model runtime. Linear
projections are batched over the chunk; recurrent state, attention caches and
the PLE convolution are advanced token by token so chunked prefill is
equivalent to single-shot prefill.

```
embed (dequant IQ4_NL row)
res_hc[4][2048] = copy(embed)
for layer 0..39:
    if layer == 1: PLE(res_hc, token history)
    mixed = HC_mix(res_hc, hc_attn)
    block = GDN(mixed) if recurrent else QSA(mixed)
    res_hc += block * (2*sigmoid(hc_attn.inject))
    mixed = HC_mix(res_hc, hc_ffn)
    block = MoE(mixed) + shared_expert(mixed)
    res_hc += block * (2*sigmoid(hc_ffn.inject))
final = HC_head(res_hc)     # no injection, mean over streams
logits = Q6_K output @ final (last token only)
```

Prefill only computes the LM head for the final token. That is important: the
Q6_K head is 5.3 GiB and reading it per prompt token would dominate.

## Hyper-connections (HC)

Four parallel residual streams replace layer norms. For each mixer:

```
xn[s] = rms_norm(res[s]) * gamma[s]                       # gamma is [2048,4]
lo_inject = W_down_inject @ xn                            # [260] = 256 lo + 4 inject
lo_inject *= 1/4
lo = silu(lo_inject[0:256])
gate = W_up @ lo                                          # [8192] -> [2048,4]
mixed = mean_s( xn[s] * sigmoid(gate[s]) )
w[s] = 2 * sigmoid(inject[s])
res[s] += block_out * w[s]
```

The final head mixer omits the `inject` rows. The stored gamma is already the
converter-folded `(1 + w)` form.

## Gated DeltaNet (30 layers)

```
qkvz = W_qkv_gate @ mixed                                 # 8192 qkv + 4096 z
qkv = silu(ssm_conv(qkvz_qkv, history))                   # depthwise k=4, F32
q = l2norm_128(head); k = l2norm_128(head); v untouched
beta = sigmoid(ba[0:32])
gate = softplus(ba[32:64] + ssm_dt) * ssm_a                # negative A
for each of 32 V heads (K head = hv % 16):
    M[j][i] *= exp(gate[hv])
    delta[j] = (v[j] - dot(M[j], k)) * beta[hv]
    M[j][i] += delta[j] * k[i]
    out[j] = dot(M[j], q) / sqrt(128)
out_head = rms_norm(out, ssm_norm) * sigmoid(z_head)
block = W_ssm_out @ out
```

State is `[32][128][128]` f32 = 2 MiB/layer, 60 MiB per sequence for 30 layers.
The conv history is 3 x 8192 f32 = 96 KiB/layer.

## Qwen Sparse Attention (10 layers)

Q/K/V projections are dense; attention is sparse over a selected cell list.

```
qgate = W_q @ mixed                                      # per head: 256 q | 256 gate
q,h = rms_norm(q) * q_norm; k,h = rms_norm(k) * k_norm
rope64(q, k)                                             # pairs (i, i+32), base 1e7
store k/v at pos (2 KV heads x 256)
indexer:
  k_raw = W_ik @ mixed; store raw [128] at pos
  q_idx = rms_norm(W_iq @ mixed) ; rope64(q_idx)          # 4 heads x 128
  every 4 tokens: pooled = mean(raw[4]) -> rms_norm -> rope64(block_start)
  score(pool) = sum_h relu(dot(q_idx_h, pool)) / sqrt(128)
  cells = top 512 pools' 4 cells + the incomplete tail
attention:
  for q head h (kv = h/8): softmax(q_h . k_cell / sqrt(256)) -> v
  out_h *= sigmoid(gate_h)
block = W_o @ out
```

The indexer's raw keys are cached before norm/rotation, matching the reference.
Pooling precedes norm and rotation, and the pooled key is rotated at its first
member's position.

## Mixture of experts (all 40 layers)

Router is F32 `[2048,256]`; softmax, top-8, renormalize (the reference clamps
the sum to 6.1e-5). Routed experts are Q4_K gate/up `[2048,512]` and Q5_K down
`[512,2048]` per expert. Shared expert is Q8_0 `[2048,512]`/`[512,2048]` with a
sigmoid scalar gate from `ffn_gate_inp_shexp`.

Chunked prefill groups tokens by expert so each expert block is read once per
chunk. Decode (T=1) reads 8 experts per layer, ~608 MiB/token across 40 layers.

## PLE / Engram (layer 1)

The token history (current, t-1, t-2) is hashed into 16 rows of a 160M-row
IQ4_NL table:

```
mixed_n = t0*m0 ^ ... ^ t(n-1)*m(n-1)
row(h)  = mixed_n % vocab[h] + offset[h]
```

Gathered rows form a 2048-vector. `ple_key` (BF16 2048->8192) and `ple_value`
(BF16 2048->2048) produce per-stream keys/values. A signed-sqrt sigmoid gate
modulates the value; a grouped RMS norm and a depthwise causal conv with
dilation 3 (taps at t, t-3, t-6, t-9) produce the residual addition. The conv
history is 9 x 8192 f32 per sequence.

## State and memory

Per sequence at context C:

| item | size |
|---|---|
| GDN state | 30 * 32 * 128 * 128 * 4 = 60.0 MiB |
| GDN conv | 30 * 3 * 8192 * 4 = 2.8 MiB |
| PLE conv | 9 * 8192 * 4 = 0.3 MiB |
| QSA K/V | 10 * C * 2 * 256 * 2 * 4 = 40 KiB/token |
| indexer raw | 10 * C * 128 * 4 = 5 KiB/token |
| indexer pooled | 1.25 KiB/token |

At C=16384 that is ~784 MiB per sequence. At C=1M the QSA cache alone is
~45 GiB, so the default is capped and long context needs f16 KV or eviction.

## Scheduler

The HTTP server accepts concurrent connections but serializes generation with
a mutex. Prefill is chunked (`--chunk`, default 64). Each request owns a
`SeqState`; no cross-request KV sharing yet. `generate()` samples, streams
UTF-8-safe deltas, handles stop strings, and reports OpenAI usage.

## Threading

`ThreadPool` (cores-1, capped 16) parallelizes output rows inside quantized
matmul. The optional ggml CPU kernel path has its own persistent 8-thread pool
because the hook signature is engine-agnostic. The Metal plug-in is expected to
be thread-safe; the engine may call it from worker threads.
