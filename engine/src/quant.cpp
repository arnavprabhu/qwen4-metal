#include "qwen4/quant.h"
#include "qwen4/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace qwen4 {
namespace quant {

namespace {

inline float fp16_to_f32(uint16_t h) {
    // IEEE half -> float, exact for all values.
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // subnormal: normalize
            int e = -1;
            do { mant <<= 1; ++e; } while ((mant & 0x400u) == 0);
            mant &= 0x3ffu;
            out = sign | ((uint32_t) (127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// Dequantize one block into dst (block size is known from type).
inline void dequant_block(uint32_t type, const uint8_t * src, float * dst) {
    switch (type) {
        case 0: { // F32
            std::memcpy(dst, src, 4 * 1);
            break;
        }
        case 1: { // F16
            const uint16_t h = *(const uint16_t *) src;
            dst[0] = fp16_to_f32(h);
            break;
        }
        case 30: { // BF16
            const uint16_t h = *(const uint16_t *) src;
            dst[0] = bf16_to_f32(h);
            break;
        }
        case 8: { // Q8_0
            const float d = fp16_to_f32(*(const uint16_t *) src);
            const int8_t * q = (const int8_t *) (src + 2);
            for (int i = 0; i < 32; ++i) dst[i] = d * (float) q[i];
            break;
        }
        case 12: { // Q4_K
            const float d   = fp16_to_f32(*(const uint16_t *) (src + 0));
            const float min = fp16_to_f32(*(const uint16_t *) (src + 2));
            const uint8_t * scales = src + 4;
            const uint8_t * q = src + 16;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l) dst[j + l]      = d1 * (float) (q[l] & 0x0f) - m1;
                for (int l = 0; l < 32; ++l) dst[j + 32 + l] = d2 * (float) (q[l] >> 4)   - m2;
                q += 32;
                is += 2;
            }
            break;
        }
        case 13: { // Q5_K
            const float d   = fp16_to_f32(*(const uint16_t *) (src + 0));
            const float min = fp16_to_f32(*(const uint16_t *) (src + 2));
            const uint8_t * scales = src + 4;
            const uint8_t * qh = src + 16;
            const uint8_t * ql = src + 48;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l)
                    dst[j + l] = d1 * (float) ((ql[l] & 0x0f) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l)
                    dst[j + 32 + l] = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            break;
        }
        case 14: { // Q6_K
            const uint8_t * ql = src;
            const uint8_t * qh = src + 128;
            const int8_t  * sc = (const int8_t *) (src + 192);
            const float d = fp16_to_f32(*(const uint16_t *) (src + 208));
            int out = 0;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int) ((ql[l + 0] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int) ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    dst[out + l + 0]  = d * (float) sc[is + 0] * (float) q1;
                    dst[out + l + 32] = d * (float) sc[is + 2] * (float) q2;
                    dst[out + l + 64] = d * (float) sc[is + 4] * (float) q3;
                    dst[out + l + 96] = d * (float) sc[is + 6] * (float) q4;
                }
                out += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
            break;
        }
        case 20: { // IQ4_NL
            const float d = fp16_to_f32(*(const uint16_t *) src);
            const uint8_t * qs = src + 2;
            for (int j = 0; j < 16; ++j) {
                dst[j]      = d * (float) kvalues_iq4nl[qs[j] & 0x0f];
                dst[j + 16] = d * (float) kvalues_iq4nl[qs[j] >> 4];
            }
            break;
        }
        default: fail(fmt("unsupported type in dequant_block: %u", type));
    }
}

inline void dequant_row_generic(uint32_t type, const uint8_t * src, float * dst, int64_t n) {
    const uint64_t bs = ggml_type_block_size(type);
    const uint64_t bb = ggml_type_block_bytes(type);
    if (bs == 1) {
        if (type == 0) std::memcpy(dst, src, (size_t) n * 4);
        else if (type == 1) for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(((const uint16_t *) src)[i]);
        else if (type == 30) for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(((const uint16_t *) src)[i]);
        else fail("bad scalar type");
        return;
    }
    float buf[256];
    for (int64_t i = 0; i < n; i += (int64_t) bs) {
        dequant_block(type, src + (i / (int64_t) bs) * (int64_t) bb, buf);
        const int64_t m = std::min<int64_t>(bs, n - i);
        std::memcpy(dst + i, buf, (size_t) m * sizeof(float));
    }
}

inline float dot_f32(const float * a, const float * b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) a[i] * (double) b[i];
    return (float) s;
}

// F16/BF16 matmul with NEON. These are used by the PLE projection matrices.
void matmul_half(uint32_t type, const uint8_t * W, int64_t n_in, int64_t n_out,
                 const float * X, float * Y, int64_t n_tokens, ThreadPool & pool) {
    pool.parallel_for(n_out, [&](int64_t o) {
        const uint8_t * row = W + (size_t) o * (size_t) n_in * 2;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float * x = X + (size_t) t * n_in;
            float sum = 0.0f;
#if defined(__ARM_NEON)
            int64_t i = 0;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (; i + 8 <= n_in; i += 8) {
                float32x4_t a, b;
                if (type == 30) {
                    const uint16x8_t h = vld1q_u16((const uint16_t *) (row + i * 2));
                    a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
                    b = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16));
                } else {
                    const float16x8_t h = vld1q_f16((const __fp16 *) (row + i * 2));
                    a = vcvt_f32_f16(vget_low_f16(h));
                    b = vcvt_f32_f16(vget_high_f16(h));
                }
                const float32x4_t x0 = vld1q_f32(x + i);
                const float32x4_t x1 = vld1q_f32(x + i + 4);
                acc = vfmaq_f32(acc, a, x0);
                acc = vfmaq_f32(acc, b, x1);
            }
            sum = vaddvq_f32(acc);
            for (; i < n_in; ++i) {
                const float w = type == 30
                    ? bf16_to_f32(((const uint16_t *) row)[i])
                    : fp16_to_f32(((const uint16_t *) row)[i]);
                sum += w * x[i];
            }
#else
            for (int64_t i = 0; i < n_in; ++i) {
                const float w = type == 30
                    ? bf16_to_f32(((const uint16_t *) row)[i])
                    : fp16_to_f32(((const uint16_t *) row)[i]);
                sum += w * x[i];
            }
#endif
            Y[(size_t) t * n_out + (size_t) o] = sum;
        }
    });
}

} // namespace

namespace {

ExternalMatmulFn g_external_matmul = nullptr;
ExternalMatmulFn g_cpu_fast_matmul = nullptr;

} // namespace

void set_external_matmul(ExternalMatmulFn fn) { g_external_matmul = fn; }
void set_cpu_fast_matmul(ExternalMatmulFn fn) { g_cpu_fast_matmul = fn; }

void dequant_row(uint32_t type, const uint8_t * src, float * dst, int64_t n) {
    dequant_row_generic(type, src, dst, n);
}

float dot_row(uint32_t type, const uint8_t * src, const float * x, int64_t n) {
    if (type == 0) return dot_f32((const float *) src, x, n);
    const uint64_t bs = ggml_type_block_size(type);
    const uint64_t bb = ggml_type_block_bytes(type);
    float buf[256];
    double s = 0.0;
    for (int64_t i = 0; i < n; i += (int64_t) bs) {
        dequant_block(type, src + (i / (int64_t) bs) * (int64_t) bb, buf);
        const int64_t m = std::min<int64_t>((int64_t) bs, n - i);
        s += (double) dot_f32(buf, x + i, m);
    }
    return (float) s;
}

void matmul(uint32_t type, const uint8_t * W, int64_t n_in, int64_t n_out,
            const float * X, float * Y, int64_t n_tokens, ThreadPool & pool) {
    if (n_tokens <= 0) return;
    if (type == 1 || type == 30) {
        matmul_half(type, W, n_in, n_out, X, Y, n_tokens, pool);
        return;
    }
    if (g_external_matmul && g_external_matmul(type, W, n_in, n_out, X, Y, n_tokens)) return;
    if (g_cpu_fast_matmul && g_cpu_fast_matmul(type, W, n_in, n_out, X, Y, n_tokens)) return;
    std::memset(Y, 0, (size_t) n_tokens * (size_t) n_out * sizeof(float));
    const uint64_t row_bytes = tensor_row_bytes(type, (uint64_t) n_in);
    const uint64_t bs = ggml_type_block_size(type);
    const uint64_t bb = ggml_type_block_bytes(type);

    pool.parallel_for(n_out, [&](int64_t o) {
        const uint8_t * row = W + (size_t) o * row_bytes;
        float * y = Y + (size_t) o;
        if (type == 0) {
            const float * w = (const float *) row;
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float * x = X + (size_t) t * n_in;
                y[(size_t) t * n_out] = dot_f32(w, x, n_in);
            }
            return;
        }
        float buf[256];
        for (int64_t i = 0; i < n_in; i += (int64_t) bs) {
            dequant_block(type, row + (i / (int64_t) bs) * (int64_t) bb, buf);
            const int64_t m = std::min<int64_t>((int64_t) bs, n_in - i);
            for (int64_t t = 0; t < n_tokens; ++t) {
                y[(size_t) t * n_out] += dot_f32(buf, X + (size_t) t * n_in + i, m);
            }
        }
    });
}

void dequant_rows(uint32_t type, const uint8_t * src, int64_t n_in, int64_t row0,
                  int64_t n_rows, float * dst) {
    const uint64_t row_bytes = tensor_row_bytes(type, (uint64_t) n_in);
    for (int64_t r = 0; r < n_rows; ++r) {
        dequant_row(type, src + (size_t) (row0 + r) * row_bytes, dst + (size_t) r * n_in, n_in);
    }
}

} // namespace quant
} // namespace qwen4
