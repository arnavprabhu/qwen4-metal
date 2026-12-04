// Numerical test: Metal kernels vs scalar GGUF reference.
//
//   ./build/test_moe_decode                 synthetic valid Q4_K/Q5_K blocks
//   ./build/test_moe_decode --data DIR      real blk.0 expert slices from the GGUF
//
// The real-data mode expects the files produced by tools/fetch_fixtures.py:
//   DIR/gate_exps.bin  8 * 589824 bytes
//   DIR/up_exps.bin    8 * 589824 bytes
//   DIR/down_exps.bin  8 * 720896 bytes
//   DIR/gate_inp.bin   256 * 2048 * 4 bytes

#include "moe_decode.h"
#include "cpu_reference.h"

#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

static constexpr int H = MOE_DECODE_HIDDEN;
static constexpr int F = MOE_DECODE_FF;
static constexpr int E = MOE_DECODE_EXPERTS;
static constexpr int K = 8;
static constexpr size_t GATE_STRIDE = (size_t) F * 144 * (H / 256); // 589824
static constexpr size_t DOWN_STRIDE = (size_t) H * 176 * (F / 256); // 720896

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

static void fill_block(uint8_t * p, size_t bytes, std::mt19937 & rng) {
    std::uniform_real_distribution<float> ddist(0.005f, 0.05f);
    std::uniform_real_distribution<float> mdist(0.002f, 0.02f);
    const uint16_t d  = f32_to_f16(ddist(rng));
    const uint16_t dm = f32_to_f16(mdist(rng));
    p[0] = (uint8_t) (d & 0xFF);  p[1] = (uint8_t) (d >> 8);
    p[2] = (uint8_t) (dm & 0xFF); p[3] = (uint8_t) (dm >> 8);
    for (size_t i = 4; i < bytes; ++i) p[i] = (uint8_t) (rng() & 0xFF);
}

static void gen_synthetic(std::vector<uint8_t> & gate, std::vector<uint8_t> & up,
                          std::vector<uint8_t> & down, std::vector<float> & ginp,
                          std::vector<float> & x) {
    std::mt19937 rng(1234);
    gate.assign(K * GATE_STRIDE, 0);
    up.assign(K * GATE_STRIDE, 0);
    down.assign(K * DOWN_STRIDE, 0);
    for (int e = 0; e < K; ++e) {
        for (size_t off = 0; off < GATE_STRIDE; off += 144) {
            fill_block(gate.data() + e * GATE_STRIDE + off, 144, rng);
            fill_block(up.data()   + e * GATE_STRIDE + off, 144, rng);
        }
        for (size_t off = 0; off < DOWN_STRIDE; off += 176) {
            fill_block(down.data() + e * DOWN_STRIDE + off, 176, rng);
        }
    }
    std::normal_distribution<float> nd(0.0f, 0.02f);
    ginp.resize((size_t) E * H);
    for (auto & v : ginp) v = nd(rng);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    x.resize(H);
    for (auto & v : x) v = nx(rng);
}

static bool read_file(const std::string & path, std::vector<uint8_t> & out, size_t expect) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t) n != expect) {
        fprintf(stderr, "%s: size %ld, expected %zu\n", path.c_str(), n, expect);
        fclose(f);
        return false;
    }
    out.resize(expect);
    const bool ok = fread(out.data(), 1, expect, f) == expect;
    fclose(f);
    return ok;
}

int main(int argc, char ** argv) {
    std::string data_dir;
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }

    std::vector<uint8_t> gate, up, down;
    std::vector<float> ginp, x;
    if (data_dir.empty()) {
        printf("mode: synthetic\n");
        gen_synthetic(gate, up, down, ginp, x);
    } else {
        printf("mode: real GGUF slices from %s\n", data_dir.c_str());
        if (!read_file(data_dir + "/gate_exps.bin", gate, K * GATE_STRIDE) ||
            !read_file(data_dir + "/up_exps.bin",   up,   K * GATE_STRIDE) ||
            !read_file(data_dir + "/down_exps.bin", down, K * DOWN_STRIDE)) {
            return 1;
        }
        std::vector<uint8_t> gb;
        if (!read_file(data_dir + "/gate_inp.bin", gb, (size_t) E * H * 4)) return 1;
        ginp.resize((size_t) E * H);
        memcpy(ginp.data(), gb.data(), gb.size());
        std::mt19937 rng(99);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        x.resize(H);
        for (auto & v : x) v = nx(rng);
    }

    // ---------------- reference ----------------
    std::vector<int32_t> ref_ids(K);
    std::vector<float>   ref_w(K);
    router_ref(x.data(), ginp.data(), K, 1.0f, ref_ids.data(), ref_w.data());

    std::vector<int32_t> ids(K);
    std::vector<float>   w(K);
    for (int k = 0; k < K; ++k) { ids[k] = k; w[k] = 1.0f / K; }
    std::vector<float> ref_out(H);
    moe_experts_ref(x.data(), gate.data(), up.data(), down.data(),
                    ids.data(), w.data(), K, ref_out.data());

    if (cpu_only) {
        double scale = 0.0, wsum = 0.0;
        for (int i = 0; i < H; ++i) scale = std::max(scale, (double) std::fabs(ref_out[i]));
        for (int k = 0; k < K; ++k) wsum += ref_w[k];
        printf("cpu-only: router ids =");
        for (int k = 0; k < K; ++k) printf(" %d", ref_ids[k]);
        printf("\n          weights sum = %.6f, |ref_out|max = %.4f\n", wsum, scale);
        printf("PASS (cpu-only)\n");
        return 0;
    }

    // ---------------- GPU ----------------
    char err[512];
    moe_decode_ctx * ctx = moe_decode_create("build/moe_decode.metallib", err, sizeof(err));
    if (!ctx) { fprintf(stderr, "moe_decode_create: %s\n", err); return 1; }

    void * b_x    = moe_decode_alloc(ctx, (size_t) H * 4);
    void * b_ginp = moe_decode_alloc(ctx, (size_t) E * H * 4);
    void * b_gate = moe_decode_alloc(ctx, gate.size());
    void * b_up   = moe_decode_alloc(ctx, up.size());
    void * b_down = moe_decode_alloc(ctx, down.size());
    void * b_ids  = moe_decode_alloc(ctx, K * 4);
    void * b_w    = moe_decode_alloc(ctx, K * 4);
    void * b_act  = moe_decode_alloc(ctx, K * F * 4);
    void * b_out  = moe_decode_alloc(ctx, H * 4);

    memcpy([(id<MTLBuffer>) b_x    contents], x.data(),    (size_t) H * 4);
    memcpy([(id<MTLBuffer>) b_ginp contents], ginp.data(), (size_t) E * H * 4);
    memcpy([(id<MTLBuffer>) b_gate contents], gate.data(), gate.size());
    memcpy([(id<MTLBuffer>) b_up   contents], up.data(),   up.size());
    memcpy([(id<MTLBuffer>) b_down contents], down.data(), down.size());

    moe_decode_router r = {};
    r.x = {b_x, 0}; r.gate_inp = {b_ginp, 0};
    r.ids = {b_ids, 0}; r.weights = {b_w, 0};
    r.top_k = K; r.w_scale = 1.0f;

    if (moe_decode_run_router(ctx, &r) != 0) { fprintf(stderr, "router run failed\n"); return 1; }
    const int32_t * gpu_ids = (const int32_t *) [(id<MTLBuffer>) b_ids contents];
    const float   * gpu_w   = (const float   *) [(id<MTLBuffer>) b_w contents];

    int id_mismatch = 0;
    for (int k = 0; k < K; ++k) if (gpu_ids[k] != ref_ids[k]) ++id_mismatch;
    double w_max_abs = 0.0;
    for (int k = 0; k < K; ++k) w_max_abs = std::max(w_max_abs, (double) std::fabs(gpu_w[k] - ref_w[k]));

    // expert test: fixed ids 0..7 (fixture covers exactly these)
    memcpy([(id<MTLBuffer>) b_ids contents], ids.data(), K * 4);
    memcpy([(id<MTLBuffer>) b_w   contents], w.data(),   K * 4);
    moe_decode_tensors t = {};
    t.x = {b_x, 0}; t.gate_exps = {b_gate, 0}; t.up_exps = {b_up, 0};
    t.down_exps = {b_down, 0}; t.ids = {b_ids, 0}; t.weights = {b_w, 0};
    t.act = {b_act, 0}; t.out = {b_out, 0}; t.top_k = K;

    if (moe_decode_run_experts(ctx, &t) != 0) { fprintf(stderr, "expert run failed\n"); return 1; }
    const float * gpu_out = (const float *) [(id<MTLBuffer>) b_out contents];

    double max_abs = 0.0, max_rel = 0.0, ref_scale = 0.0;
    int mismatches = 0;
    for (int i = 0; i < H; ++i) ref_scale = std::max(ref_scale, (double) std::fabs(ref_out[i]));
    for (int i = 0; i < H; ++i) {
        const double d = std::fabs((double) gpu_out[i] - ref_out[i]);
        max_abs = std::max(max_abs, d);
        const double magnitude = std::fabs((double) ref_out[i]);
        max_rel = std::max(max_rel, d / std::max(magnitude, 1e-30));
        if (!std::isfinite(d) || d > 2e-5 + 2e-5 * magnitude) {
            ++mismatches;
        }
    }

    printf("router  : ids mismatched %d/%d, max |dw| = %.3e\n", id_mismatch, K, w_max_abs);
    printf("experts : ref |y|max = %.3f, max |dy| = %.3e, max rel = %.3e\n", ref_scale, max_abs, max_rel);
    printf("          gpu[0..3] = %.6f %.6f %.6f %.6f\n", gpu_out[0], gpu_out[1], gpu_out[2], gpu_out[3]);
    printf("          ref[0..3] = %.6f %.6f %.6f %.6f\n", ref_out[0], ref_out[1], ref_out[2], ref_out[3]);

    const bool pass = id_mismatch == 0 && w_max_abs < 1e-5 && mismatches == 0;
    printf("experts : %d/%d rows outside combined error tolerance\n", mismatches, H);
    printf("%s\n", pass ? "PASS" : "FAIL");

    for (void * b : {b_x, b_ginp, b_gate, b_up, b_down, b_ids, b_w, b_act, b_out}) {
        moe_decode_free_buffer(ctx, b);
    }
    moe_decode_destroy(ctx);
    return pass ? 0 : 1;
}
