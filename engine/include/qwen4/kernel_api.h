// Stable C ABI for the custom Metal (or other accelerator) kernel plug-in.
//
// The engine owns scheduling, GGUF addressing and the CPU reference path. A
// plug-in may replace any subset of the hot kernels. Every entry point returns
// 0 on success; a non-zero return makes the engine fall back to its CPU kernel
// for that call. Calls can arrive from multiple worker threads, so the
// implementation must be thread-safe (or serialize internally).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_KERNEL_ABI_VERSION 1

typedef struct qwen4_kernel_ctx qwen4_kernel_ctx;

typedef struct qwen4_kernel_api {
    uint32_t abi_version;
    const char * name;

    // Create/destroy a device context. `metallib` may be NULL; `err` is
    // optional and must be NUL-terminated on failure.
    int (*init)(const char * metallib, qwen4_kernel_ctx ** out_ctx, char * err, size_t err_len);
    void (*destroy)(qwen4_kernel_ctx * ctx);

    // y[t, o] = sum_i x[t, i] * W[o, i]. W is row-major GGML blocks of
    // `ggml_type` (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, F32, F16, BF16).
    // This is the dominant decode/prefill primitive.
    int (*matmul_q)(qwen4_kernel_ctx * ctx,
                    uint32_t ggml_type,
                    const void * w,
                    int64_t n_in,
                    int64_t n_out,
                    const float * x,
                    float * y,
                    int64_t n_tokens);

    // One GDN delta-rule step for one token. State is M[j][i] per v-head:
    // state[h * dim * dim + j * dim + i], matching the engine's fused layout.
    // q/k are L2-normalized, gate is log-decay per v-head, beta is per v-head.
    int (*gdn_step)(qwen4_kernel_ctx * ctx,
                    const float * q,      // [n_k_heads * dim]
                    const float * k,      // [n_k_heads * dim]
                    const float * v,      // [n_v_heads * dim]
                    const float * gate,   // [n_v_heads]
                    const float * beta,   // [n_v_heads]
                    float * state,        // [n_v_heads * dim * dim]
                    float * out,          // [n_v_heads * dim]
                    int n_k_heads,
                    int n_v_heads,
                    int dim);

    // Hyper-connection mixer for n_tokens rows. res is [T, hc*n_embd] with
    // streams contiguous. down is [hc*n_embd, hc_lr+hc] (merged inject),
    // up is [hc_lr, hc*n_embd]. Outputs mixed [T, n_embd] and inject [T, hc].
    int (*hc_mix)(qwen4_kernel_ctx * ctx,
                  const float * res,
                  int n_tokens,
                  const float * gamma,
                  const float * down,
                  const float * up,
                  int n_embd,
                  int hc,
                  int hc_lr,
                  float * mixed,
                  float * inject);

    // Dense GQA over an explicit selected-cell list (QSA sparse attention).
    int (*qsa_attend)(qwen4_kernel_ctx * ctx,
                      const float * q,        // [n_heads, head_dim]
                      const float * k,        // [n_cells, n_kv, head_dim]
                      const float * v,        // [n_cells, n_kv, head_dim]
                      const int32_t * cells,
                      int n_cells,
                      int n_heads,
                      int n_kv,
                      int head_dim,
                      const float * gate,     // [n_heads, head_dim]
                      float * out);           // [n_heads, head_dim]

    // Grouped MoE for one expert. x is [n_tokens, n_embd]; gate/up are
    // [n_embd, n_ff]; down is [n_ff, n_embd]; out is accumulated by caller.
    int (*moe_expert)(qwen4_kernel_ctx * ctx,
                      uint32_t ggml_type,
                      const void * gate_w,
                      const void * up_w,
                      const void * down_w,
                      const float * x,
                      int n_tokens,
                      int n_embd,
                      int n_ff,
                      float * out);
} qwen4_kernel_api;

// Required entry point.
typedef const qwen4_kernel_api * (*qwen4_get_kernel_api_fn)(void);
const qwen4_kernel_api * qwen4_get_kernel_api(void);

// Optional decode extension for 256 experts, 2048 input/output features,
// 512 intermediate features, and eight routed experts in ascending ID order.
// Tensors are gate, up, and down in that order. A successful call adds the
// weighted routed output to out. A failure leaves out untouched.
typedef struct qwen4_moe_tensor {
    uint32_t type;
    const void * weights;
} qwen4_moe_tensor;
typedef int (*qwen4_moe_decode_fn)(qwen4_kernel_ctx *, const qwen4_moe_tensor *,
    const uint32_t *, const float *, const float *, float *);
int qwen4_moe_decode(qwen4_kernel_ctx * ctx, const qwen4_moe_tensor tensors[3],
    const uint32_t ids[8], const float weights[8], const float input[2048], float out[2048]);

#ifdef __cplusplus
}
#endif
