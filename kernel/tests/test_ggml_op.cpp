// Validates the patched ggml op (GGML_OP_MOE_DECODE) on the CPU backend.
//
// Build against the patched llama.cpp tree:
//   clang++ -std=c++17 -O2 test_ggml_op.cpp -I<src>/ggml/include \
//       -L<build>/bin -lggml -lggml-cpu -lggml-base -Wl,-rpath,<build>/bin
//
// This checks the graph wiring, the view/scratch layout and the CPU fallback
// against the independent dequantize-then-dot reference in cpu_reference.cpp.
// The Metal path is compiled but must be run separately (see README).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "cpu_reference.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr int H = 2048, F = 512, E = 256, K = 8;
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

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

static void gen_synthetic(std::vector<uint8_t> & gate, std::vector<uint8_t> & up,
                          std::vector<uint8_t> & down, std::vector<float> & ginp,
                          std::vector<float> & x) {
    std::mt19937 rng(1234);
    gate.assign(K * GATE_STRIDE, 0);
    up.assign(K * GATE_STRIDE, 0);
    down.assign(K * DOWN_STRIDE, 0);
    std::uniform_real_distribution<float> ddist(0.005f, 0.05f), mdist(0.002f, 0.02f);
    auto fill = [&](uint8_t * p, size_t bytes) {
        const uint16_t d = f32_to_f16(ddist(rng)), dm = f32_to_f16(mdist(rng));
        p[0] = (uint8_t) d; p[1] = (uint8_t) (d >> 8);
        p[2] = (uint8_t) dm; p[3] = (uint8_t) (dm >> 8);
        for (size_t i = 4; i < bytes; ++i) p[i] = (uint8_t) (rng() & 0xFF);
    };
    for (int e = 0; e < K; ++e) {
        for (size_t o = 0; o < GATE_STRIDE; o += 144) { fill(gate.data() + e*GATE_STRIDE + o, 144); fill(up.data() + e*GATE_STRIDE + o, 144); }
        for (size_t o = 0; o < DOWN_STRIDE; o += 176) fill(down.data() + e*DOWN_STRIDE + o, 176);
    }
    std::normal_distribution<float> nd(0.0f, 0.02f), nx(0.0f, 1.0f);
    ginp.resize((size_t) E * H);
    for (auto & v : ginp) v = nd(rng);
    x.resize(H);
    for (auto & v : x) v = nx(rng);
}

int main(int argc, char ** argv) {
    std::string dir;
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--data") && i + 1 < argc) dir = argv[++i];

    std::vector<uint8_t> gate, up, down;
    std::vector<float> ginp, x;
    if (dir.empty()) {
        printf("mode: synthetic\n");
        gen_synthetic(gate, up, down, ginp, x);
    } else {
        printf("mode: fixtures %s\n", dir.c_str());
        if (!read_file(dir + "/gate_exps.bin", gate, K*GATE_STRIDE) ||
            !read_file(dir + "/up_exps.bin", up, K*GATE_STRIDE) ||
            !read_file(dir + "/down_exps.bin", down, K*DOWN_STRIDE)) return 1;
        std::vector<uint8_t> gb;
        if (!read_file(dir + "/gate_inp.bin", gb, (size_t) E*H*4)) return 1;
        ginp.resize((size_t) E*H);
        memcpy(ginp.data(), gb.data(), gb.size());
        std::mt19937 rng(99);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        x.resize(H);
        for (auto & v : x) v = nx(rng);
    }

    std::vector<int32_t> ids(K);
    std::vector<float> w(K);
    for (int k = 0; k < K; ++k) { ids[k] = k; w[k] = 0.125f; }

    std::vector<float> ref(H);
    moe_experts_ref(x.data(), gate.data(), up.data(), down.data(), ids.data(), w.data(), K, ref.data());

    // ---------------- patched ggml graph ----------------
    struct ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1);
    struct ggml_tensor * t_g = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, F, E);
    struct ggml_tensor * t_u = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, F, E);
    struct ggml_tensor * t_d = ggml_new_tensor_3d(ctx, GGML_TYPE_Q5_K, F, H, E);
    struct ggml_tensor * t_i = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, K);
    struct ggml_tensor * t_w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, 1);

    // ---- the stock llama.cpp graph, built from the same tensors ----
    // gate/up mul_mat_id -> swiglu -> * weights -> down mul_mat_id -> 8 views + adds
    struct ggml_tensor * x3   = ggml_reshape_3d(ctx, t_x, H, 1, 1);
    struct ggml_tensor * g_g  = ggml_mul_mat_id(ctx, t_g, x3, t_i);
    struct ggml_tensor * g_u  = ggml_mul_mat_id(ctx, t_u, x3, t_i);
    struct ggml_tensor * g_a  = ggml_swiglu_split(ctx, g_g, g_u);
    struct ggml_tensor * g_aw = ggml_mul(ctx, g_a, t_w);
    struct ggml_tensor * g_d  = ggml_mul_mat_id(ctx, t_d, g_aw, t_i);
    struct ggml_tensor * g_s  = ggml_view_2d(ctx, g_d, H, 1, g_d->nb[2], 0);
    for (int k = 1; k < K; ++k) {
        g_s = ggml_add(ctx, g_s, ggml_view_2d(ctx, g_d, H, 1, g_d->nb[2], k*g_d->nb[1]));
    }
    struct ggml_cgraph * gf2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf2, g_s);

    // same stock graph with exact F32 copies of the 8 experts: removes the CPU
    // backend's Q8 activation quantization from the comparison.
    std::vector<float> gf32(8*F*H), uf32(8*F*H), df32(8*H*F);
    for (int e = 0; e < 8; ++e) {
        for (int j = 0; j < F; ++j) {
            dequant_q4_k_row(gate.data() + (size_t) e*GATE_STRIDE + (size_t) j*1152, &gf32[((size_t) e*F + j)*H], H);
            dequant_q4_k_row(up.data()   + (size_t) e*GATE_STRIDE + (size_t) j*1152, &uf32[((size_t) e*F + j)*H], H);
        }
        for (int o = 0; o < H; ++o) {
            dequant_q5_k_row(down.data() + (size_t) e*DOWN_STRIDE + (size_t) o*352, &df32[((size_t) e*H + o)*F], F);
        }
    }
    struct ggml_tensor * f_g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, F, 8);
    struct ggml_tensor * f_u = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, F, 8);
    struct ggml_tensor * f_d = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, F, H, 8);
    struct ggml_tensor * f_gg = ggml_mul_mat_id(ctx, f_g, x3, t_i);
    struct ggml_tensor * f_uu = ggml_mul_mat_id(ctx, f_u, x3, t_i);
    struct ggml_tensor * f_a  = ggml_swiglu_split(ctx, f_gg, f_uu);
    struct ggml_tensor * f_aw = ggml_mul(ctx, f_a, t_w);
    struct ggml_tensor * f_dn = ggml_mul_mat_id(ctx, f_d, f_aw, t_i);
    struct ggml_tensor * f_s  = ggml_view_2d(ctx, f_dn, H, 1, f_dn->nb[2], 0);
    for (int k = 1; k < K; ++k) {
        f_s = ggml_add(ctx, f_s, ggml_view_2d(ctx, f_dn, H, 1, f_dn->nb[2], k*f_dn->nb[1]));
    }
    struct ggml_cgraph * gf3 = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf3, f_s);

    struct ggml_tensor * res = ggml_moe_decode(ctx, t_x, t_g, t_u, t_d, t_i, t_w);
    struct ggml_tensor * all = res->view_src;

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_alloc_ctx_tensors(ctx, backend);

    memcpy(t_x->data, x.data(), x.size()*4);
    // only the 8 fixture experts are loaded; the other expert rows stay zero
    memcpy(t_g->data, gate.data(), gate.size());
    memcpy(t_u->data, up.data(), up.size());
    memcpy(t_d->data, down.data(), down.size());
    memcpy(t_i->data, ids.data(), ids.size()*4);
    memcpy(t_w->data, w.data(), w.size()*4);
    memcpy(f_g->data, gf32.data(), gf32.size()*4);
    memcpy(f_u->data, uf32.data(), uf32.size()*4);
    memcpy(f_d->data, df32.data(), df32.size()*4);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        return 1;
    }

    const float * out = (const float *) all->data;

    if (ggml_backend_graph_compute(backend, gf2) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "stock graph compute failed\n");
        return 1;
    }
    const float * stock = (const float *) g_s->data;

    if (ggml_backend_graph_compute(backend, gf3) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "exact-F32 stock graph compute failed\n");
        return 1;
    }
    const float * stock_f32 = (const float *) f_s->data;

    double mx = 0, mx_rel = 0, scale = 0;
    for (int i = 0; i < H; ++i) scale = std::max(scale, (double) std::fabs(ref[i]));
    for (int i = 0; i < H; ++i) {
        const double d = std::fabs((double) out[i] - ref[i]);
        mx = std::max(mx, d);
        mx_rel = std::max(mx_rel, d / (std::fabs(ref[i]) + 1e-30));
    }
    double mx_stock = 0, mx_stock_f32 = 0;
    for (int i = 0; i < H; ++i) {
        mx_stock     = std::max(mx_stock,     (double) std::fabs((double) out[i] - stock[i]));
        mx_stock_f32 = std::max(mx_stock_f32, (double) std::fabs((double) out[i] - stock_f32[i]));
    }
    printf("fused vs stock (Q4_K, CPU quantized act): max |dy| = %.3e\n", mx_stock);
    printf("fused vs stock (exact F32 weights):       max |dy| = %.3e\n", mx_stock_f32);
    printf("ggml op vs reference: |y|max %.4f, max |dy| %.3e, max rel %.3e\n", scale, mx, mx_rel);
    printf("out[0..3] = %.6f %.6f %.6f %.6f\n", out[0], out[1], out[2], out[3]);
    printf("ref[0..3] = %.6f %.6f %.6f %.6f\n", ref[0], ref[1], ref[2], ref[3]);

    // the Q4_K stock path quantizes activations to Q8 on CPU (~1% here);
    // the exact-F32 copy must agree to float rounding.
    const bool pass = mx < 1e-5 * std::max(1.0, scale) &&
                      mx_stock_f32 < 1e-5 * std::max(1.0, scale) &&
                      mx_stock < 5e-2 * std::max(1.0, scale);
    printf("%s\n", pass ? "PASS" : "FAIL");

    ggml_backend_free(backend);
    ggml_free(ctx);
    return pass ? 0 : 1;
}
