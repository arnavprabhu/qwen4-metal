#include <metal_stdlib>
using namespace metal;

struct Shape {
    uint blocks;
    uint rows;
    uint tokens;
};

static inline float dot_q8(device const uchar * block, device const float * x, uint lane) {
    const float scale = float(*reinterpret_cast<device const half *>(block));
    return scale * float(reinterpret_cast<device const char *>(block + 2)[lane]) * x[lane];
}

template<bool Five>
static inline float dot_q45(device const uchar * block, device const float * x, uint lane) {
    const float d = float(*reinterpret_cast<device const half *>(block));
    const float m = float(*reinterpret_cast<device const half *>(block + 2));
    device const uchar * scales = block + 4;
    device const uchar * low = block + (Five ? 48 : 16);
    float sum = 0;
    for (uint k = 0; k < 8; ++k) {
        const uint ds = k < 4 ? scales[k] & 63 : (scales[k + 4] & 15) | ((scales[k - 4] >> 6) << 4);
        const uint ms = k < 4 ? scales[k + 4] & 63 : (scales[k + 4] >> 4) | ((scales[k] >> 6) << 4);
        const uint nibble = (low[(k / 2) * 32 + lane] >> (4 * (k % 2))) & 15;
        const uint high = Five ? ((block[16 + lane] >> k) & 1) << 4 : 0;
        sum = fma(d * float(ds * (nibble | high)) - m * float(ms), x[k * 32 + lane], sum);
    }
    return sum;
}

static inline float dot_q6(device const uchar * block, device const float * x, uint lane) {
    device const char * scales = reinterpret_cast<device const char *>(block + 192);
    const float d = float(*reinterpret_cast<device const half *>(block + 208));
    float sum = 0;
    for (uint half_block = 0; half_block < 2; ++half_block) {
        const uint high = block[128 + half_block * 32 + lane];
        for (uint plane = 0; plane < 4; ++plane) {
            const uint low = block[half_block * 64 + (plane % 2) * 32 + lane];
            const uint six_bits = ((low >> (plane >= 2 ? 4 : 0)) & 15) | (((high >> (2 * plane)) & 3) << 4);
            const int s = scales[half_block * 8 + plane * 2 + lane / 16];
            sum = fma(d * float(s * (int(six_bits) - 32)), x[half_block * 128 + plane * 32 + lane], sum);
        }
    }
    return sum;
}

template<uint Format, uint Bytes, uint Width>
static inline void multiply_row(device const uchar * weights, device const float * x, device float * y,
                                constant Shape & shape, uint2 tile, uint simd, uint lane) {
    const uint row = tile.x * 4 + simd;
    if (row >= shape.rows) {
        return;
    }
    device const uchar * blocks = weights + size_t(row) * shape.blocks * Bytes;
    x += size_t(tile.y) * shape.blocks * Width;
    float sum = 0;
    for (uint b = 0; b < shape.blocks; ++b) {
        device const uchar * block = blocks + b * Bytes;
        device const float * vector = x + b * Width;
        if (Format == 8) {
            sum += dot_q8(block, vector, lane);
        } else if (Format == 12 || Format == 13) {
            sum += dot_q45<Format == 13>(block, vector, lane);
        } else {
            sum += dot_q6(block, vector, lane);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        y[size_t(tile.y) * shape.rows + row] = sum;
    }
}

#define MATVEC(NAME, FORMAT, BYTES, WIDTH) \
kernel void NAME(device const uchar * w [[buffer(0)]], device const float * x [[buffer(1)]], \
                 device float * y [[buffer(2)]], constant Shape & shape [[buffer(3)]], \
                 uint2 tile [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    multiply_row<FORMAT, BYTES, WIDTH>(w, x, y, shape, tile, simd, lane); \
}

MATVEC(q8_rows, 8, 34, 32)
MATVEC(q4_rows, 12, 144, 256)
MATVEC(q5_rows, 13, 176, 256)
MATVEC(q6_rows, 14, 210, 256)

kernel void q8_prompt_rows(device const uchar * weights [[buffer(0)]],
                           device const float * inputs [[buffer(1)]],
                           device float * output [[buffer(2)]],
                           constant Shape & shape [[buffer(3)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tile.x * 4 + simd;
    if (row >= shape.rows) {
        return;
    }
    const uint first = tile.y * 4;
    const uint count = min(4u, shape.tokens - first);
    const uint width = shape.blocks * 32;
    device const uchar * row_weights = weights + size_t(row) * shape.blocks * 34;
    device const float * vectors = inputs + size_t(first) * width;
    float sums[4] = {0, 0, 0, 0};
    for (uint b = 0; b < shape.blocks; ++b) {
        device const uchar * block = row_weights + b * 34;
        const float d = float(*reinterpret_cast<device const half *>(block));
        const float w = d * float(reinterpret_cast<device const char *>(block + 2)[lane]);
        for (uint tok = 0; tok < count; ++tok) {
            sums[tok] += w * vectors[tok * width + b * 32 + lane];
        }
    }
    for (uint tok = 0; tok < count; ++tok) {
        const float sum = simd_sum(sums[tok]);
        if (lane == 0) {
            output[size_t(first + tok) * shape.rows + row] = sum;
        }
    }
}

struct ExpertFormat {
    uint bytes;
    uint type;
};

struct Routing {
    ExpertFormat gate;
    ExpertFormat up;
    ExpertFormat down;
    uint ids[8];
    float weights[8];
};

template<uint Blocks, uint Rows>
static inline float expert_dot(device const uchar * weights, device const float * input,
                               ExpertFormat format, uint expert, uint row, uint lane) {
    device const uchar * blocks = weights + (expert * Rows + row) * Blocks * format.bytes;
    float value = 0;
    for (uint b = 0; b < Blocks; ++b) {
        device const uchar * block = blocks + b * format.bytes;
        device const float * vector = input + b * 256;
        if (format.type == 12) {
            value += dot_q45<false>(block, vector, lane);
        } else if (format.type == 13) {
            value += dot_q45<true>(block, vector, lane);
        } else {
            value += dot_q6(block, vector, lane);
        }
    }
    return simd_sum(value);
}

kernel void routed_gate_up(device const uchar * gate [[buffer(0)]],
                           device const uchar * up [[buffer(1)]],
                           device const float * input [[buffer(2)]],
                           device float * activation [[buffer(3)]],
                           constant Routing & routing [[buffer(4)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tile.x * 4 + simd;
    const uint expert = routing.ids[tile.y];
    const float g = expert_dot<8, 512>(gate, input, routing.gate, expert, row, lane);
    const float u = expert_dot<8, 512>(up, input, routing.up, expert, row, lane);
    if (lane == 0) {
        activation[tile.y * 512 + row] = (g / (1.0f + exp(-g))) * u;
    }
}

kernel void routed_down(device const uchar * down [[buffer(0)]],
                        device const float * activation [[buffer(1)]],
                        device float * output [[buffer(2)]],
                        constant Routing & routing [[buffer(3)]],
                        uint tile [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tile * 4 + simd;
    float total = lane == 0 ? output[row] : 0;
    for (uint e = 0; e < 8; ++e) {
        const float value = expert_dot<2, 2048>(down, activation + e * 512,
                                               routing.down, routing.ids[e], row, lane);
        total += routing.weights[e] * value;
    }
    if (lane == 0) {
        output[row] = total;
    }
}
