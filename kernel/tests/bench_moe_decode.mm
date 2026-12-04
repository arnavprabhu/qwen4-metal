// GPU microbenchmark for the fused MoE decode kernels.
//
//   ./build/bench_moe_decode [--data DIR] [--iters N]
//
// Reports per-dispatch GPU time (MTLCommandBuffer GPU timestamps, median) and
// effective bytes/s for one layer at top_k=8.  This measures the MoE block only;
// end-to-end tok/s must be measured with llama-bench/llama-server A/B (README).

#include "moe_decode.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr int H = MOE_DECODE_HIDDEN, F = MOE_DECODE_FF, E = MOE_DECODE_EXPERTS, K = 8;
static constexpr size_t GATE_STRIDE = (size_t) F * 144 * (H / 256);
static constexpr size_t DOWN_STRIDE = (size_t) H * 176 * (F / 256);

static bool read_file(const std::string & p, std::vector<uint8_t> & out, size_t n) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if ((size_t) sz != n) { fclose(f); return false; }
    out.resize(n);
    const bool ok = fread(out.data(), 1, n, f) == n;
    fclose(f);
    return ok;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

int main(int argc, char ** argv) {
    std::string dir;
    int iters = 200;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    }

    std::vector<uint8_t> gate(K * GATE_STRIDE), up(K * GATE_STRIDE), down(K * DOWN_STRIDE);
    std::vector<float> ginp((size_t) E * H), x(H);
    if (!dir.empty()) {
        if (!read_file(dir + "/gate_exps.bin", gate, gate.size()) ||
            !read_file(dir + "/up_exps.bin", up, up.size()) ||
            !read_file(dir + "/down_exps.bin", down, down.size())) {
            fprintf(stderr, "cannot read fixtures from %s\n", dir.c_str());
            return 1;
        }
        std::vector<uint8_t> gb;
        if (!read_file(dir + "/gate_inp.bin", gb, ginp.size() * 4)) return 1;
        memcpy(ginp.data(), gb.data(), gb.size());
        printf("fixtures: real GGUF blk.0 slices\n");
    } else {
        // synthetic but valid blocks, enough to exercise the memory path
        std::mt19937 rng(7);
        for (auto & v : gate) v = rng() & 0xFF;
        for (auto & v : up) v = rng() & 0xFF;
        for (auto & v : down) v = rng() & 0xFF;
        std::normal_distribution<float> nd(0.0f, 0.02f);
        for (auto & v : ginp) v = nd(rng);
        printf("fixtures: synthetic\n");
    }
    std::mt19937 rng(99);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (auto & v : x) v = nx(rng);

    char err[512];
    moe_decode_ctx * ctx = moe_decode_create("build/moe_decode.metallib", err, sizeof(err));
    if (!ctx) { fprintf(stderr, "%s\n", err); return 1; }

    void * b_x = moe_decode_alloc(ctx, (size_t) H * 4);
    void * b_ginp = moe_decode_alloc(ctx, ginp.size() * 4);
    void * b_gate = moe_decode_alloc(ctx, gate.size());
    void * b_up = moe_decode_alloc(ctx, up.size());
    void * b_down = moe_decode_alloc(ctx, down.size());
    void * b_ids = moe_decode_alloc(ctx, K * 4);
    void * b_w = moe_decode_alloc(ctx, K * 4);
    void * b_act = moe_decode_alloc(ctx, K * F * 4);
    void * b_out = moe_decode_alloc(ctx, H * 4);

    memcpy([(id<MTLBuffer>) b_x contents], x.data(), x.size() * 4);
    memcpy([(id<MTLBuffer>) b_ginp contents], ginp.data(), ginp.size() * 4);
    memcpy([(id<MTLBuffer>) b_gate contents], gate.data(), gate.size());
    memcpy([(id<MTLBuffer>) b_up contents], up.data(), up.size());
    memcpy([(id<MTLBuffer>) b_down contents], down.data(), down.size());
    int32_t ids[K]; float w[K];
    for (int k = 0; k < K; ++k) { ids[k] = k; w[k] = 0.125f; }
    memcpy([(id<MTLBuffer>) b_ids contents], ids, sizeof(ids));
    memcpy([(id<MTLBuffer>) b_w contents], w, sizeof(w));

    moe_decode_router r = {};
    r.x = {b_x, 0}; r.gate_inp = {b_ginp, 0}; r.ids = {b_ids, 0}; r.weights = {b_w, 0};
    r.top_k = K; r.w_scale = 1.0f;

    moe_decode_tensors t = {};
    t.x = {b_x, 0}; t.gate_exps = {b_gate, 0}; t.up_exps = {b_up, 0}; t.down_exps = {b_down, 0};
    t.ids = {b_ids, 0}; t.weights = {b_w, 0}; t.act = {b_act, 0}; t.out = {b_out, 0};
    t.top_k = K;

    auto time_router = [&]() -> double {
        void * cb = moe_decode_command_buffer(ctx);
        moe_decode_encode_router(ctx, cb, &r);
        double us = 0.0;
        moe_decode_submit(ctx, cb, &us);
        return us;
    };
    auto time_experts = [&]() -> double {
        memcpy([(id<MTLBuffer>) b_ids contents], ids, sizeof(ids));
        memcpy([(id<MTLBuffer>) b_w contents], w, sizeof(w));
        void * cb = moe_decode_command_buffer(ctx);
        moe_decode_encode_experts(ctx, cb, &t);
        double us = 0.0;
        moe_decode_submit(ctx, cb, &us);
        return us;
    };

    for (int i = 0; i < 20; ++i) { time_router(); time_experts(); }

    std::vector<double> tr, te;
    for (int i = 0; i < iters; ++i) { tr.push_back(time_router()); te.push_back(time_experts()); }

    const double mr = median(tr), me = median(te);
    const double bytes = (double) K * (2.0 * GATE_STRIDE + DOWN_STRIDE);
    const double gbs = bytes / (me * 1e-6) / 1e9;
    const double per_layer = mr + me;
    const double proj_ms = per_layer * 40 / 1000.0;

    printf("router        : %8.2f us  (median of %d)\n", mr, iters);
    printf("experts 2-kern: %8.2f us  (median of %d)\n", me, iters);
    printf("per layer     : %8.2f us  -> 40 layers %.3f ms (MoE only)\n", per_layer, proj_ms);
    printf("expert bytes  : %8.1f MB/layer, %.1f GB/s at median\n", bytes / 1e6, gbs);
    printf("MoE-only ceiling: %.1f tok/s (ignores attention, LM head, HC, PLE)\n", 1000.0 / proj_ms);

    for (void * b : {b_x, b_ginp, b_gate, b_up, b_down, b_ids, b_w, b_act, b_out}) moe_decode_free_buffer(ctx, b);
    moe_decode_destroy(ctx);
    return 0;
}
