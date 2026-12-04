// CPU simulation of the Metal lane decomposition.
//
// This does not replace the on-device test: it exists so the byte offsets,
// nibble extraction and Q5_K high-bit mapping used by moe_decode.metal can be
// validated without touching the GPU.  It reads the same bytes with the same
// per-lane scheme and compares against the independent dequantize-then-dot
// reference in cpu_reference.cpp.

#include "cpu_reference.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

static constexpr int H = 2048, F = 512, K = 8;
static constexpr size_t GATE_STRIDE = (size_t) F * 144 * (H / 256);
static constexpr size_t DOWN_STRIDE = (size_t) H * 176 * (F / 256);

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}
static float f16_to_f32_sim(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FF, bits;
    if (exp == 0) {
        if (!mant) bits = sign;
        else { exp = 127 - 14; while (!(mant & 0x400)) { mant <<= 1; --exp; } mant &= 0x3FF; bits = sign | (exp << 23) | (mant << 13); }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static void fill_block(uint8_t * p, size_t bytes, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dd(0.005f, 0.05f), md(0.002f, 0.02f);
    const uint16_t d = f32_to_f16(dd(rng)), dm = f32_to_f16(md(rng));
    p[0] = (uint8_t) d; p[1] = (uint8_t) (d >> 8);
    p[2] = (uint8_t) dm; p[3] = (uint8_t) (dm >> 8);
    for (size_t i = 4; i < bytes; ++i) p[i] = (uint8_t) (rng() & 0xFF);
}
static void sm(unsigned j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)); m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}

// kernel 2 (gate/up): one row, 32 lanes
static void row_gate_up(const uint8_t * g, const uint8_t * u, const float * x, float * out) {
    float lane_acc[32][2];
    for (int lane = 0; lane < 32; ++lane) {
        const int blk = lane >> 2, grp = lane & 3;
        const uint8_t * gb = g + (size_t) blk * 144;
        const uint8_t * ub = u + (size_t) blk * 144;
        const float dg = f16_to_f32_sim(gb[0] | (gb[1] << 8)), mdg = f16_to_f32_sim(gb[2] | (gb[3] << 8));
        const float du = f16_to_f32_sim(ub[0] | (ub[1] << 8)), mdu = f16_to_f32_sim(ub[2] | (ub[3] << 8));
        uint8_t g0, gm0, g1, gm1, u0, um0, u1, um1;
        sm(2 * grp, gb + 4, g0, gm0); sm(2 * grp + 1, gb + 4, g1, gm1);
        sm(2 * grp, ub + 4, u0, um0); sm(2 * grp + 1, ub + 4, u1, um1);
        const float dg0 = dg * g0, mg0 = mdg * gm0, dg1 = dg * g1, mg1 = mdg * gm1;
        const float du0 = du * u0, mu0 = mdu * um0, du1 = du * u1, mu1 = mdu * um1;
        const uint8_t * qg = gb + 16 + 32 * grp;
        const uint8_t * qu = ub + 16 + 32 * grp;
        float ag = 0, au = 0;
        for (int l = 0; l < 32; ++l) {
            const float x0 = x[lane * 64 + l], x1 = x[lane * 64 + l + 32];
            ag += x0 * (dg0 * (qg[l] & 15) - mg0) + x1 * (dg1 * (qg[l] >> 4) - mg1);
            au += x0 * (du0 * (qu[l] & 15) - mu0) + x1 * (du1 * (qu[l] >> 4) - mu1);
        }
        lane_acc[lane][0] = ag; lane_acc[lane][1] = au;
    }
    float gs = 0, us = 0;
    for (int l = 0; l < 32; ++l) { gs += lane_acc[l][0]; us += lane_acc[l][1]; }
    out[0] = gs;
    out[1] = us;
}

// kernel 3 (down): one output row, 32 lanes, 8 experts
static float row_down(const uint8_t * down, const int32_t * ids, const float * act, int row) {
    float lane_acc[32];
    for (int lane = 0; lane < 32; ++lane) {
        const int blk = lane >> 4;
        const int v = (lane & 15) * 16;
        const int s = v >> 5, voff = v & 31;
        float acc = 0;
        for (int e = 0; e < K; ++e) {
            const uint8_t * rp = down + (size_t) ids[e] * DOWN_STRIDE + (size_t) row * 352 + blk * 176;
            const float d = f16_to_f32_sim(rp[0] | (rp[1] << 8)), md = f16_to_f32_sim(rp[2] | (rp[3] << 8));
            uint8_t sc, mi; sm(s, rp + 4, sc, mi);
            const float d1 = d * sc, m1 = md * mi;
            const uint8_t * ql = rp + 48 + 32 * (s >> 1) + voff;
            const uint8_t * qh = rp + 16 + voff;
            const float * a = act + e * F + blk * 256 + s * 32 + voff;
            const uint8_t bit = (uint8_t) (1u << s);
            const bool hi = (s & 1) != 0;
            for (int t = 0; t < 16; ++t) {
                const int q4 = hi ? (ql[t] >> 4) : (ql[t] & 15);
                const int q5 = q4 + ((qh[t] & bit) ? 16 : 0);
                acc += a[t] * (d1 * q5 - m1);
            }
        }
        lane_acc[lane] = acc;
    }
    float s = 0;
    for (int l = 0; l < 32; ++l) s += lane_acc[l];
    return s;
}

int main() {
    std::mt19937 rng(1234);
    std::vector<uint8_t> gate(K * GATE_STRIDE), up(K * GATE_STRIDE), down(K * DOWN_STRIDE);
    for (int e = 0; e < K; ++e) {
        for (size_t o = 0; o < GATE_STRIDE; o += 144) { fill_block(gate.data() + e * GATE_STRIDE + o, 144, rng); fill_block(up.data() + e * GATE_STRIDE + o, 144, rng); }
        for (size_t o = 0; o < DOWN_STRIDE; o += 176) fill_block(down.data() + e * DOWN_STRIDE + o, 176, rng);
    }
    std::vector<float> x(H);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (auto & v : x) v = nx(rng);

    std::vector<int32_t> ids(K);
    std::vector<float> w(K);
    for (int k = 0; k < K; ++k) { ids[k] = k; w[k] = 1.0f / K; }

    std::vector<float> ref(H);
    moe_experts_ref(x.data(), gate.data(), up.data(), down.data(), ids.data(), w.data(), K, ref.data());

    // exact per-expert act from the reference, then weight it like kernel 2 does
    std::vector<float> act(K * F);
    moe_act_ref(x.data(), gate.data(), up.data(), ids.data(), K, act.data());
    for (int k = 0; k < K; ++k) for (int j = 0; j < F; ++j) act[k * F + j] *= w[k];

    std::vector<float> sim(H);
    for (int r = 0; r < H; ++r) sim[r] = row_down(down.data(), ids.data(), act.data(), r);

    double mx = 0, mx_rel = 0;
    for (int i = 0; i < H; ++i) {
        const double d = std::fabs(sim[i] - ref[i]);
        mx = std::max(mx, d);
        mx_rel = std::max(mx_rel, d / (std::fabs(ref[i]) + 1e-30));
    }
    printf("lane sim vs reference: max |dy| = %.3e, max rel = %.3e\n", mx, mx_rel);

    // gate/up decomposition check on one row against dot_q4_k_row
    float got[2];
    row_gate_up(gate.data(), up.data(), x.data(), got);
    const float g = dot_q4_k_row(gate.data(), x.data(), H);
    const float u = dot_q4_k_row(up.data(), x.data(), H);
    printf("gate/up row0: sim(g,u) = (%.6f, %.6f), ref = (%.6f, %.6f)\n", got[0], got[1], g, u);

    const bool pass = mx_rel < 1e-5 &&
                      std::fabs(got[0] - g) < 1e-5 * std::max(1.0f, std::fabs(g)) &&
                      std::fabs(got[1] - u) < 1e-5 * std::max(1.0f, std::fabs(u));
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
