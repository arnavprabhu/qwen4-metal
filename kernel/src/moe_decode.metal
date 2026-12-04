// Fused MoE decode kernels for Qwen4-35B-A3B (qwen4exp) UD-Q4_K_XL.
//
// Target layout, taken from the real GGUF (see kernel/README.md):
//   ffn_gate_exps : Q4_K [2048, 512, 256]  (ne0 = hidden, ne1 = moe_ff, ne2 = expert)
//   ffn_up_exps   : Q4_K [2048, 512, 256]
//   ffn_down_exps : Q5_K [512, 2048, 256]  (ne0 = moe_ff, ne1 = hidden, ne2 = expert)
//   ffn_gate_inp  : F32  [2048, 256]
//
// Decode (n_tokens == 1) only.  Three kernels:
//   1. moe_router_top8      : router logits -> softmax -> top-k -> normalized weights
//   2. moe_gate_up_swiglu   : silu(gate_e . x) * (up_e . x) * w_e for every selected expert
//   3. moe_down_weighted    : sum_e w_e * (down_e . act_e)
//
// Kernels 2 and 3 can also be driven by ids/weights produced by llama.cpp;
// see moe_decode.h.  All accumulation is fp32.
//
// Only Q4_K for gate/up and Q5_K for down are instantiated: that is what the
// UD-Q4_K_XL quantization actually contains.  Other quants are rejected by the
// host wrapper so a mismatch can never silently produce wrong tokens.

#include <metal_stdlib>
using namespace metal;

constant constexpr int kHidden   = 2048;
constant constexpr int kFF       = 512;
constant constexpr int kExperts  = 256;
constant constexpr int kMaxTopK  = 8;
constant constexpr int kRowsPerTG = 4;   // one simdgroup per row

constant constexpr int kQ4KBlockBytes = 144; // d(2) + dmin(2) + scales(12) + qs(128)
constant constexpr int kQ5KBlockBytes = 176; // d(2) + dmin(2) + scales(12) + qh(32) + qs(128)
constant constexpr int kQ4KRowBytes = (kHidden / 256) * kQ4KBlockBytes; // 1152
constant constexpr int kQ5KRowBytes = (kFF     / 256) * kQ5KBlockBytes; // 352

struct scale_min {
    uchar d;
    uchar m;
};

// same 6-bit unpacking as ggml get_scale_min_k4()
static inline scale_min get_scale_min_k4(int j, device const uchar * q) {
    scale_min r;
    if (j < 4) {
        r.d = q[j]     & 63;
        r.m = q[j + 4] & 63;
    } else {
        r.d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        r.m = (q[j + 4] >> 4  ) | ((q[j    ] >> 6) << 4);
    }
    return r;
}

// ---------------------------------------------------------------------------
// 1. router: x . gate_inp -> sigmoid/softmax -> top-k -> normalized weights
// ---------------------------------------------------------------------------
// One threadgroup of 256 threads, one thread per expert.  The router weights
// are F32 for this model (2 MiB per layer); the dot is 2048 MACs per thread.
kernel void moe_router_top8(
        device const float * x        [[buffer(0)]],
        device const float * gate_inp [[buffer(1)]], // [kHidden, kExperts] row per expert
        device int         * ids      [[buffer(2)]], // [kMaxTopK] out
        device float       * weights  [[buffer(3)]], // [kMaxTopK] out
        constant int       & top_k    [[buffer(4)]],
        constant float     & w_scale  [[buffer(5)]],
        uint   tid  [[thread_index_in_threadgroup]],
        uint   tgsz [[threads_per_threadgroup]]) {

    threadgroup float sh[256];
    threadgroup float probs[256];

    const int e = (int) tid;

    float acc = 0.0f;
    if (e < kExperts) {
        const device float * w = gate_inp + (size_t) e * kHidden;
        for (int i = 0; i < kHidden; ++i) {
            acc += w[i] * x[i];
        }
    }
    sh[e] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // max
    for (uint s = tgsz >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mx = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // exp + sum
    sh[e] = (e < kExperts) ? exp(acc - mx) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgsz >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = sh[0];

    // sh[e] was overwritten by the reduction, recompute the normalized prob
    probs[e] = (e < kExperts) ? exp(acc - mx) / sum : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int   bi[kMaxTopK];
        float bv[kMaxTopK];
        for (int k = 0; k < kMaxTopK; ++k) { bi[k] = -1; bv[k] = -INFINITY; }
        const int kk = min(top_k, kMaxTopK);
        for (int i = 0; i < kExperts; ++i) {
            const float v = probs[i];
            if (v > bv[kk - 1]) {
                int pos = kk - 1;
                while (pos > 0 && bv[pos - 1] < v) {
                    bv[pos] = bv[pos - 1];
                    bi[pos] = bi[pos - 1];
                    --pos;
                }
                bv[pos] = v;
                bi[pos] = i;
            }
        }
        float s = 0.0f;
        for (int k = 0; k < kk; ++k) s += bv[k];
        // llama.cpp clamps the sum to the smallest f16 normal before dividing
        const float denom = max(s, 6.103515625e-5f);
        for (int k = 0; k < kk; ++k) {
            ids[k]     = bi[k];
            weights[k] = bv[k] / denom * w_scale;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. gate/up/swiglu for all selected experts
// ---------------------------------------------------------------------------
// grid = top_k * (kFF / kRowsPerTG) threadgroups, 32*kRowsPerTG threads.
// Each simdgroup owns one (expert, row).  Every lane covers 64 contiguous
// values = one 64-value group of a Q4_K super-block (32 low nibbles + 32 high
// nibbles), so a lane needs exactly one scale/min pair per half.
kernel void moe_gate_up_swiglu(
        device const float * x       [[buffer(0)]],
        device const uchar * gate_w  [[buffer(1)]],
        device const uchar * up_w    [[buffer(2)]],
        device const int   * ids     [[buffer(3)]],
        device const float * weights [[buffer(4)]],
        device float       * act     [[buffer(5)]], // [kMaxTopK * kFF] out
        constant int       & top_k   [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {

    const int rb_per_e = kFF / kRowsPerTG;
    const int e   = (int) (tgpig.x / rb_per_e);
    const int rb  = (int) (tgpig.x % rb_per_e);
    const int row = rb * kRowsPerTG + (int) sgitg;
    if (e >= top_k || row >= kFF) return;

    const int expert = ids[e];
    if (expert < 0 || expert >= kExperts) return;

    const int blk = (int) (lane >> 2);   // 0..7
    const int grp = (int) (lane & 3);    // 64-value group inside the block

    const size_t row_off = (size_t) expert * (kFF * kQ4KRowBytes) + (size_t) row * kQ4KRowBytes;
    const device uchar * gb = gate_w + row_off + blk * kQ4KBlockBytes;
    const device uchar * ub = up_w   + row_off + blk * kQ4KBlockBytes;

    const float dg  = (float) *((device const half *) (gb + 0));
    const float mdg = (float) *((device const half *) (gb + 2));
    const float du  = (float) *((device const half *) (ub + 0));
    const float mdu = (float) *((device const half *) (ub + 2));

    const scale_min sg0 = get_scale_min_k4(2 * grp + 0, gb + 4);
    const scale_min sg1 = get_scale_min_k4(2 * grp + 1, gb + 4);
    const scale_min su0 = get_scale_min_k4(2 * grp + 0, ub + 4);
    const scale_min su1 = get_scale_min_k4(2 * grp + 1, ub + 4);

    const float dg0 = dg * sg0.d, mg0 = mdg * sg0.m;
    const float dg1 = dg * sg1.d, mg1 = mdg * sg1.m;
    const float du0 = du * su0.d, mu0 = mdu * su0.m;
    const float du1 = du * su1.d, mu1 = mdu * su1.m;

    const device uchar * qg = gb + 16 + 32 * grp;
    const device uchar * qu = ub + 16 + 32 * grp;

    const int xbase = lane * 64;
    float ag = 0.0f;
    float au = 0.0f;

    for (int l = 0; l < 32; ++l) {
        const uchar qgv = qg[l];
        const uchar quv = qu[l];
        const float x0 = x[xbase + l];
        const float x1 = x[xbase + l + 32];
        ag += x0 * (dg0 * (float) (qgv & 0x0F) - mg0);
        ag += x1 * (dg1 * (float) (qgv >> 4)   - mg1);
        au += x0 * (du0 * (float) (quv & 0x0F) - mu0);
        au += x1 * (du1 * (float) (quv >> 4)   - mu1);
    }

    const float g = simd_sum(ag);
    const float u = simd_sum(au);

    if (lane == 0) {
        // ggml silu: x / (1 + exp(-x))
        const float s = g / (1.0f + exp(-g));
        act[e * kFF + row] = s * u * weights[e];
    }
}

// ---------------------------------------------------------------------------
// 3. down projection + weighted sum over the selected experts
// ---------------------------------------------------------------------------
// grid = kHidden / kRowsPerTG threadgroups.  One simdgroup per output row.
// Each lane covers 16 contiguous values of the 512-value Q5_K row: half of one
// 32-value sub-block.  The low nibble is in qs, the 5th bit in qh bit s.
kernel void moe_down_weighted(
        device const uchar * down_w  [[buffer(0)]],
        device const int   * ids     [[buffer(1)]],
        device const float * act     [[buffer(2)]], // already multiplied by router weight
        device float       * out     [[buffer(3)]], // [kHidden]
        constant int       & top_k   [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {

    const int row = (int) (tgpig.x * kRowsPerTG + sgitg);
    if (row >= kHidden) return;

    const int blk  = (int) (lane >> 4);      // 0 or 1 (512 = 2 x 256)
    const int v    = ((int) lane & 15) * 16; // 0,16,...,240
    const int s    = v >> 5;                 // sub-block 0..7
    const int voff = v & 31;                 // 0 or 16

    float acc = 0.0f;

    for (int e = 0; e < top_k; ++e) {
        const int expert = ids[e];
        if (expert < 0 || expert >= kExperts) continue;

        const device uchar * rp = down_w + (size_t) expert * (kHidden * kQ5KRowBytes)
                                         + (size_t) row * kQ5KRowBytes + blk * kQ5KBlockBytes;
        const float d  = (float) *((device const half *) (rp + 0));
        const float md = (float) *((device const half *) (rp + 2));

        const scale_min sm = get_scale_min_k4(s, rp + 4);
        const float d1 = d  * sm.d;
        const float m1 = md * sm.m;

        const device uchar * ql = rp + 48 + 32 * (s >> 1) + voff;
        const device uchar * qh = rp + 16 + voff;
        const device float * a  = act + e * kFF + blk * 256 + s * 32 + voff;

        const uchar bit = (uchar) (1u << s);
        const bool  hi  = (s & 1) != 0;

        for (int t = 0; t < 16; ++t) {
            const int q4 = hi ? (ql[t] >> 4) : (ql[t] & 0x0F);
            const int q5 = q4 + ((qh[t] & bit) ? 16 : 0);
            acc += a[t] * (d1 * (float) q5 - m1);
        }
    }

    const float total = simd_sum(acc);
    if (lane == 0) out[row] = total;
}
