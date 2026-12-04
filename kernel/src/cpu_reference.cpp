#include "cpu_reference.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

static constexpr int QK = 256;
static constexpr int Q4K_BYTES = 144;
static constexpr int Q5K_BYTES = 176;

static inline float f16_to_f32(uint16_t h) {
    // IEEE binary16 -> binary32, no table
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j]     & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4)   | ((q[j    ] >> 6) << 4));
    }
}

void dequant_q4_k_row(const uint8_t * row, float * out, int n) {
    const int nb = n / QK;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * Q4K_BYTES;
        const float d  = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
        const float dm = f16_to_f32((uint16_t) (blk[2] | (blk[3] << 8)));
        const uint8_t * scales = blk + 4;
        const uint8_t * qs = blk + 16;
        float * y = out + (size_t) b * QK;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j + 0, scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, scales, sc1, m1);
            const float d0 = d * sc0, mn0 = dm * m0;
            const float d1 = d * sc1, mn1 = dm * m1;
            const uint8_t * q = qs + 32 * j;
            for (int l = 0; l < 32; ++l) {
                y[j * 64 + l]      = d0 * (q[l] & 0x0F) - mn0;
                y[j * 64 + 32 + l] = d1 * (q[l] >> 4)   - mn1;
            }
        }
    }
}

void dequant_q5_k_row(const uint8_t * row, float * out, int n) {
    const int nb = n / QK;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + (size_t) b * Q5K_BYTES;
        const float d  = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
        const float dm = f16_to_f32((uint16_t) (blk[2] | (blk[3] << 8)));
        const uint8_t * scales = blk + 4;
        const uint8_t * qh = blk + 16;
        const uint8_t * qs = blk + 48;
        float * y = out + (size_t) b * QK;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j + 0, scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, scales, sc1, m1);
            const float d0 = d * sc0, mn0 = dm * m0;
            const float d1 = d * sc1, mn1 = dm * m1;
            const uint8_t * ql = qs + 32 * j;
            const uint8_t u0 = (uint8_t) (1u << (2 * j));
            const uint8_t u1 = (uint8_t) (2u << (2 * j));
            for (int l = 0; l < 32; ++l) {
                const int lo = (ql[l] & 0x0F) + ((qh[l] & u0) ? 16 : 0);
                const int hi = (ql[l] >> 4)   + ((qh[l] & u1) ? 16 : 0);
                y[j * 64 + l]      = d0 * lo - mn0;
                y[j * 64 + 32 + l] = d1 * hi - mn1;
            }
        }
    }
}

float dot_q4_k_row(const uint8_t * row, const float * x, int n) {
    float tmp[QK];
    float acc = 0.0f;
    for (int b = 0; b < n / QK; ++b) {
        dequant_q4_k_row(row + (size_t) b * Q4K_BYTES, tmp, QK);
        for (int i = 0; i < QK; ++i) acc += tmp[i] * x[b * QK + i];
    }
    return acc;
}

float dot_q5_k_row(const uint8_t * row, const float * x, int n) {
    float tmp[QK];
    float acc = 0.0f;
    for (int b = 0; b < n / QK; ++b) {
        dequant_q5_k_row(row + (size_t) b * Q5K_BYTES, tmp, QK);
        for (int i = 0; i < QK; ++i) acc += tmp[i] * x[b * QK + i];
    }
    return acc;
}

void router_ref(const float * x, const float * gate_inp, int top_k, float w_scale,
                int32_t * ids, float * weights) {
    constexpr int E = 256, H = 2048;
    std::vector<float> logits(E), probs(E);
    int argmax = 0;
    for (int e = 0; e < E; ++e) {
        float a = 0.0f;
        for (int i = 0; i < H; ++i) a += gate_inp[e * H + i] * x[i];
        logits[e] = a;
        if (a > logits[argmax]) argmax = e;
    }
    const float mx = logits[argmax];
    double sum = 0.0;
    for (int e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - mx); sum += probs[e]; }
    for (int e = 0; e < E; ++e) probs[e] = (float) (probs[e] / sum);

    // descending top-k, stable on ties
    std::vector<int> idx(E);
    for (int i = 0; i < E; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                      [&](int a, int b) { return probs[a] > probs[b] || (probs[a] == probs[b] && a < b); });

    double s = 0.0;
    for (int k = 0; k < top_k; ++k) { ids[k] = idx[k]; s += probs[idx[k]]; }
    const float denom = std::max((float) s, 6.103515625e-5f);
    for (int k = 0; k < top_k; ++k) weights[k] = probs[idx[k]] / denom * w_scale;
}

void moe_act_ref(const float * x, const uint8_t * gate_exps, const uint8_t * up_exps,
                 const int32_t * ids, int top_k, float * act) {
    constexpr int H = 2048, F = 512;
    constexpr size_t GATE_STRIDE = (size_t) F * H / QK * Q4K_BYTES; // 512*1152 = 589824
    for (int k = 0; k < top_k; ++k) {
        const uint8_t * g = gate_exps + (size_t) ids[k] * GATE_STRIDE;
        const uint8_t * u = up_exps   + (size_t) ids[k] * GATE_STRIDE;
        for (int j = 0; j < F; ++j) {
            const float gv = dot_q4_k_row(g + (size_t) j * (H / QK * Q4K_BYTES), x, H);
            const float uv = dot_q4_k_row(u + (size_t) j * (H / QK * Q4K_BYTES), x, H);
            const float s = gv / (1.0f + std::exp(-gv));
            act[k * F + j] = s * uv;
        }
    }
}

void moe_experts_ref(const float * x, const uint8_t * gate_exps, const uint8_t * up_exps,
                     const uint8_t * down_exps, const int32_t * ids, const float * weights,
                     int top_k, float * out) {
    constexpr int H = 2048, F = 512;
    constexpr size_t DOWN_STRIDE = (size_t) H * F / QK * Q5K_BYTES; // 2048*352 = 720896

    std::vector<float> act((size_t) top_k * F);
    moe_act_ref(x, gate_exps, up_exps, ids, top_k, act.data());

    std::vector<float> row(H);
    for (int o = 0; o < H; ++o) {
        double a = 0.0;
        for (int k = 0; k < top_k; ++k) {
            const uint8_t * dwn = down_exps + (size_t) ids[k] * DOWN_STRIDE;
            const float * av = act.data() + (size_t) k * F;
            float dot = 0.0f;
            for (int b = 0; b < F / QK; ++b) {
                dequant_q5_k_row(dwn + (size_t) o * (F / QK * Q5K_BYTES) + (size_t) b * Q5K_BYTES, row.data(), QK);
                for (int i = 0; i < QK; ++i) dot += row[i] * av[b * QK + i];
            }
            a += (double) weights[k] * dot;
        }
        out[o] = (float) a;
    }
}
