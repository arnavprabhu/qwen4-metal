// Scalar reference for the Qwen4 Q4_K/Q5_K routed-MoE decode step.
// Deliberately independent of the Metal code: reads the same block bytes with
// the same public GGUF layout, dequantizes to float, then does the arithmetic.

#ifndef MOE_CPU_REFERENCE_H
#define MOE_CPU_REFERENCE_H

#include <stdint.h>
#include <stddef.h>

void dequant_q4_k_row(const uint8_t * row, float * out, int n);
void dequant_q5_k_row(const uint8_t * row, float * out, int n);

float dot_q4_k_row(const uint8_t * row, const float * x, int n);
float dot_q5_k_row(const uint8_t * row, const float * x, int n);

// Full router: softmax over all experts, top-k, renormalize, scale.
void router_ref(const float * x,
                const float * gate_inp,   // [256][2048]
                int top_k, float w_scale,
                int32_t * ids, float * weights);

// Routed expert FFN:
//   act_e[j] = silu(gate_e[j] . x) * (up_e[j] . x)
//   out[o]   = sum_e w_e * (down_e[o] . act_e)
// gate/up are [expert][512][2048] Q4_K, down is [expert][2048][512] Q5_K.
void moe_experts_ref(const float * x,
                     const uint8_t * gate_exps,
                     const uint8_t * up_exps,
                     const uint8_t * down_exps,
                     const int32_t * ids,
                     const float * weights,
                     int top_k,
                     float * out);

// Per-expert activations, exported for debugging.
void moe_act_ref(const float * x,
                 const uint8_t * gate_exps,
                 const uint8_t * up_exps,
                 const int32_t * ids,
                 int top_k,
                 float * act); // [top_k][512], not router-weighted

#endif
