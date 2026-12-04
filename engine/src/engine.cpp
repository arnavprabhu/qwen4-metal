#include "qwen4/engine.h"
#include "qwen4/ggml_cpu_plugin.h"
#include "qwen4/metal_plugin.h"
#include "qwen4/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>

namespace qwen4 {

namespace {

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::expf(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }
inline float softplusf(float x) { return x > 20.0f ? x : std::log1pf(std::expf(x)); }

inline void softmax_inplace(float * x, int n) {
    float m = -INFINITY;
    for (int i = 0; i < n; ++i) m = std::max(m, x[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i) { x[i] = std::expf(x[i] - m); s += x[i]; }
    const float inv = (float) (1.0 / s);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

} // namespace

int64_t SeqState::bytes() const {
    int64_t n = 0;
    for (const auto & v : gdn) n += (int64_t) v.size() * 4;
    for (const auto & v : conv) n += (int64_t) v.size() * 4;
    for (const auto & v : k) n += (int64_t) v.size() * 4;
    for (const auto & v : v) n += (int64_t) v.size() * 4;
    for (const auto & v : idx_k) n += (int64_t) v.size() * 4;
    for (const auto & v : idx_pool) n += (int64_t) v.size() * 4;
    n += (int64_t) ple_hist.size() * 4;
    return n;
}

void SeqState::reset() {
    pos = 0;
    prev1 = prev2 = -1;
    for (auto & v : gdn) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : conv) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : v) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : idx_k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto & v : idx_pool) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(ple_hist.begin(), ple_hist.end(), 0.0f);
    prompt_ms = decode_ms = 0.0;
    n_prompt = n_decode = 0;
}

Engine::~Engine() { shutdown(); }

void Engine::init(Model * model, const EngineOptions & opts) {
    model_ = model;
    opts_ = opts;
    pool_owner_ = std::make_unique<ThreadPool>(opts.n_threads);
    pool_ = pool_owner_.get();
    cap_t_ = std::max(1, opts.prefill_chunk);
    ensure_scratch(cap_t_);
    logits_.assign((size_t) model_->config().n_vocab, 0.0f);
    final_.assign((size_t) model_->config().n_embd, 0.0f);
    const int max_pools = std::max(1, opts.ctx / std::max(1, model_->config().kpool));
    const int max_sel = model_->config().idx_top_k + model_->config().kpool + 8;
    tok_score_.assign((size_t) std::max(max_pools, max_sel) + 8, 0.0f);
    top_idx_.resize((size_t) max_pools + 8);
    top_val_.resize(top_idx_.size());
    sel_cells_.resize((size_t) model_->config().idx_top_k + model_->config().kpool + 8);
    route_idx_.assign((size_t) model_->config().n_expert_used, 0);
    route_w_.assign((size_t) model_->config().n_expert_used, 0.0f);
    expert_tokens_.resize((size_t) model_->config().n_expert);
    expert_weights_.resize((size_t) model_->config().n_expert);
    for (auto & v : expert_tokens_) v.reserve(64);
    for (auto & v : expert_weights_) v.reserve(64);

    tok_q_.assign((size_t) model_->config().n_head * model_->config().head_dim, 0.0f);
    tok_k_.assign((size_t) model_->config().n_head_kv * model_->config().head_dim, 0.0f);
    tok_v_.assign((size_t) model_->config().n_head_kv * model_->config().head_dim, 0.0f);
    tok_gate_.assign((size_t) model_->config().n_head * model_->config().head_dim, 0.0f);
    tok_out_.assign((size_t) model_->config().n_head * model_->config().head_dim, 0.0f);
    tok_idxq_.assign((size_t) model_->config().idx_heads * model_->config().idx_dim, 0.0f);
    tok_z_.assign((size_t) model_->config().ssm_inner, 0.0f);
    const int conv_ch = 2 * model_->config().ssm_state * model_->config().ssm_groups +
                        model_->config().ssm_state * model_->config().ssm_dt_rank;
    tok_conv_.assign((size_t) conv_ch, 0.0f);

    metal_enabled_ = false;
    cpu_fast_ = false;
    {
        std::string err;
        if (ggml_cpu_load(err)) {
            cpu_fast_ = true;
            quant::set_cpu_fast_matmul(ggml_cpu_matmul);
            if (opts.verbose) {
                std::fprintf(stderr, "ggml CPU kernel plugin: %s\n", ggml_cpu_name().c_str());
            }
        } else if (opts.verbose) {
            std::fprintf(stderr, "ggml CPU kernel plugin not loaded: %s\n", err.c_str());
        }
    }
    if (opts.use_metal_plugin) {
        std::string path = opts.metal_lib;
        if (path.empty()) {
            const char * env = std::getenv("QWEN4_METAL_LIB");
            if (env) path = env;
        }
        if (path.empty()) {
            const char * candidates[] = {
                "build/libqwen4metal.dylib",
                "engine/build/libqwen4metal.dylib",
                "kernel/build/libqwen4metal.dylib",
                "kernel/libqwen4metal.dylib",
                "../kernel/build/libqwen4metal.dylib",
                "optimizations/native-metal/build/libqwen4-kernels.dylib",
                "../optimizations/native-metal/build/libqwen4-kernels.dylib",
                "build/libqwen4-kernels.dylib",
            };
            for (const char * c : candidates) {
                if (file_exists(c)) { path = c; break; }
            }
        }
        if (!path.empty()) {
            std::string err;
            if (metal_plugin_load(path, err)) {
                metal_enabled_ = true;
                quant::set_external_matmul(metal_plugin_matmul);
                if (opts.verbose) {
                    std::fprintf(stderr, "metal plug-in: %s (%s)\n", metal_plugin_name().c_str(), path.c_str());
                }
            } else if (opts.verbose) {
                std::fprintf(stderr, "metal plug-in not loaded: %s\n", err.c_str());
            }
        }
    }
    const char * routed_moe = std::getenv("QWEN4_CPU_ROUTED_MOE");
    cpu_routed_moe_ = cpu_fast_ && !metal_enabled_ && (!routed_moe || std::strcmp(routed_moe, "0") != 0);
    const char * gdn = std::getenv("QWEN4_CPU_PARALLEL_GDN");
    parallel_gdn_decode_ = !metal_enabled_ && (!gdn || std::strcmp(gdn, "0") != 0);
    const char * hc = std::getenv("QWEN4_CPU_FUSED_HC");
    fused_hc_decode_ = cpu_fast_ && !metal_enabled_ && (!hc || std::strcmp(hc, "0") != 0);
}

void Engine::shutdown() {
    if (metal_enabled_) {
        quant::set_external_matmul(nullptr);
        metal_plugin_unload();
    }
    if (cpu_fast_) {
        quant::set_cpu_fast_matmul(nullptr);
        ggml_cpu_unload();
    }
    metal_enabled_ = false;
    cpu_fast_ = false;
    pool_ = nullptr;
    pool_owner_.reset();
}

void Engine::ensure_scratch(int T) {
    if (T <= cap_t_ && !res_.empty()) return;
    cap_t_ = std::max(T, cap_t_);
    const auto & c = model_->config();
    const int E = c.n_embd, H = c.hc_dim;
    res_.assign((size_t) cap_t_ * H, 0.0f);
    xn_.assign((size_t) cap_t_ * H, 0.0f);
    hc_gate_.assign((size_t) cap_t_ * H, 0.0f);
    mixed_.assign((size_t) cap_t_ * E, 0.0f);
    block_.assign((size_t) cap_t_ * E, 0.0f);
    lo_inject_.assign((size_t) cap_t_ * (c.hc_lr + c.hc), 0.0f);
    lo_.assign((size_t) cap_t_ * c.hc_lr, 0.0f);
    hc_mix_.assign((size_t) cap_t_ * E, 0.0f);
    tmp_.assign((size_t) cap_t_ * 12288, 0.0f);
    tmp2_.assign((size_t) cap_t_ * H, 0.0f);
    z_.assign((size_t) cap_t_ * c.ssm_inner, 0.0f);
    gdn_out_.assign((size_t) cap_t_ * c.ssm_inner, 0.0f);
    qkv_.assign((size_t) cap_t_ * 12288, 0.0f);
    qraw_.assign((size_t) cap_t_ * (c.n_head * c.head_dim * 2), 0.0f);
    kraw_.assign((size_t) cap_t_ * (c.n_head_kv * c.head_dim), 0.0f);
    vraw_.assign((size_t) cap_t_ * (c.n_head_kv * c.head_dim), 0.0f);
    idxq_.assign((size_t) cap_t_ * (c.idx_heads * c.idx_dim), 0.0f);
    idxk_.assign((size_t) cap_t_ * c.idx_dim, 0.0f);
    ple_emb_.assign((size_t) cap_t_ * (c.ple_n_heads * c.ple_head_dim), 0.0f);
    ple_key_.assign((size_t) cap_t_ * H, 0.0f);
    ple_val_.assign((size_t) cap_t_ * E, 0.0f);
    ple_gated_.assign((size_t) cap_t_ * H, 0.0f);
    gate_.assign((size_t) cap_t_ * c.n_ff_exp, 0.0f);
    up_.assign((size_t) cap_t_ * c.n_ff_exp, 0.0f);
    act_.assign((size_t) cap_t_ * c.n_ff_exp, 0.0f);
    down_.assign((size_t) cap_t_ * E, 0.0f);
    moe_out_.assign((size_t) cap_t_ * E, 0.0f);
    router_.assign((size_t) cap_t_ * c.n_expert, 0.0f);
}

SeqState Engine::make_state(int seq_id) {
    const auto & c = model_->config();
    SeqState st;
    st.id = seq_id;
    st.ctx = opts_.ctx;
    st.gdn.resize((size_t) c.n_layer);
    st.conv.resize((size_t) c.n_layer);
    st.k.resize((size_t) c.n_layer);
    st.v.resize((size_t) c.n_layer);
    st.idx_k.resize((size_t) c.n_layer);
    st.idx_pool.resize((size_t) c.n_layer);

    const int conv_ch = 2 * c.ssm_state * c.ssm_groups + c.ssm_state * c.ssm_dt_rank;
    for (int il = 0; il < c.n_layer; ++il) {
        if (c.recr(il)) {
            st.gdn[il].assign((size_t) c.ssm_dt_rank * c.ssm_state * c.ssm_state, 0.0f);
            st.conv[il].assign((size_t) (c.ssm_conv - 1) * conv_ch, 0.0f);
        } else {
            st.k[il].assign((size_t) st.ctx * c.n_head_kv * c.head_dim, 0.0f);
            st.v[il].assign((size_t) st.ctx * c.n_head_kv * c.head_dim, 0.0f);
            st.idx_k[il].assign((size_t) st.ctx * c.idx_dim, 0.0f);
            st.idx_pool[il].assign((size_t) ((st.ctx + c.kpool - 1) / c.kpool) * c.idx_dim, 0.0f);
        }
    }
    st.ple_hist.assign((size_t) (c.ple_conv - 1) * c.ple_ngram * c.hc_dim, 0.0f);
    return st;
}

void Engine::free_state(SeqState & st) {
    st = SeqState{};
}

void Engine::rms_norm(const float * x, const float * w, int n, float eps, float * y) const {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const float inv = 1.0f / std::sqrtf((float) (ss / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void Engine::l2_norm_head(const float * x, int n, float eps, float * y) const {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const float inv = 1.0f / std::sqrtf((float) ss + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
}

void Engine::apply_rope(float * v, int n_heads, int head_dim, int pos) const {
    const auto & c = model_->config();
    const int nrot = c.n_rot;
    const int half = nrot / 2;
    for (int h = 0; h < n_heads; ++h) {
        float * x = v + (size_t) h * head_dim;
        for (int i = 0; i < half; ++i) {
            const float freq = std::powf(c.rope_base, -2.0f * (float) i / (float) nrot);
            const float theta = (float) pos * freq;
            const float cs = std::cosf(theta), sn = std::sinf(theta);
            const float a = x[i], b = x[i + half];
            x[i] = a * cs - b * sn;
            x[i + half] = a * sn + b * cs;
        }
    }
}

void Engine::hc_mix(const std::string & prefix, const float * res, int T, float * mixed, float * inject, bool head) {
    const auto & c = model_->config();
    const int E = c.n_embd, H = c.hc_dim, HC = c.hc;
    const std::string gamma_name = head ? "output_hc_norm.weight" : prefix + "_norm.weight";
    const std::string down_name  = head ? "output_hc_down.weight" : prefix + "_down_inject.weight";
    const std::string up_name    = head ? "output_hc_up.weight"   : prefix + "_up.weight";
    const float * gamma = model_->f32(gamma_name);
    const MatView down = model_->mat(down_name);
    const MatView up = model_->mat(up_name);

    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < HC; ++s) {
            rms_norm(res + (size_t) t * H + (size_t) s * E, gamma + (size_t) s * E, E, c.eps,
                     xn_.data() + (size_t) t * H + (size_t) s * E);
        }
    }

    const int n_lo = c.hc_lr;
    quant::matmul(down.type, down.data, down.n_in, down.n_out, xn_.data(), lo_inject_.data(), T, *pool_);
    for (int t = 0; t < T; ++t) {
        const float * src = lo_inject_.data() + (size_t) t * down.n_out;
        float * dst = lo_.data() + (size_t) t * n_lo;
        const float inv_hc = 1.0f / (float) HC;
        for (int i = 0; i < n_lo; ++i) dst[i] = siluf(src[i] * inv_hc);
        if (!head) {
            for (int s = 0; s < HC; ++s) inject[(size_t) t * HC + s] = src[n_lo + s] * inv_hc;
        }
    }

    if (fused_hc_decode_ && T == 1 && HC == 4 && E == 2048 && n_lo == 256 &&
        up.type == 8 && up.n_in == n_lo && up.n_out == H) {
        ggml_cpu_hc_up(up.data, lo_.data(), xn_.data(), mixed, *pool_);
        return;
    }
    quant::matmul(up.type, up.data, up.n_in, up.n_out, lo_.data(), hc_gate_.data(), T, *pool_);
    for (int t = 0; t < T; ++t) {
        float * m = mixed + (size_t) t * E;
        for (int e = 0; e < E; ++e) m[e] = 0.0f;
        for (int s = 0; s < HC; ++s) {
            const float * x = xn_.data() + (size_t) t * H + (size_t) s * E;
            const float * g = hc_gate_.data() + (size_t) t * H + (size_t) s * E;
            for (int e = 0; e < E; ++e) m[e] += x[e] * sigmoidf(g[e]);
        }
        const float inv_hc = 1.0f / (float) HC;
        for (int e = 0; e < E; ++e) m[e] *= inv_hc;
    }
}

void Engine::hc_combine(float * res, const float * block, const float * inject, int T) {
    const auto & c = model_->config();
    const int E = c.n_embd, H = c.hc_dim, HC = c.hc;
    for (int t = 0; t < T; ++t) {
        const float * b = block + (size_t) t * E;
        for (int s = 0; s < HC; ++s) {
            const float w = 2.0f * sigmoidf(inject[(size_t) t * HC + s]);
            float * r = res + (size_t) t * H + (size_t) s * E;
            for (int e = 0; e < E; ++e) r[e] += b[e] * w;
        }
    }
}

void Engine::head_mix(const float * res_last, float * out) {
    const auto & c = model_->config();
    const int E = c.n_embd, H = c.hc_dim, HC = c.hc;
    const float * gamma = model_->f32("output_hc_norm.weight");
    const MatView down = model_->mat("output_hc_down.weight");
    const MatView up = model_->mat("output_hc_up.weight");

    for (int s = 0; s < HC; ++s) {
        rms_norm(res_last + (size_t) s * E, gamma + (size_t) s * E, E, c.eps,
                 xn_.data() + (size_t) s * E);
    }
    quant::matmul(down.type, down.data, down.n_in, down.n_out, xn_.data(), lo_inject_.data(), 1, *pool_);
    for (int i = 0; i < c.hc_lr; ++i) lo_inject_[i] = siluf(lo_inject_[i] / (float) HC);
    quant::matmul(up.type, up.data, up.n_in, up.n_out, lo_inject_.data(), hc_gate_.data(), 1, *pool_);
    for (int e = 0; e < E; ++e) out[e] = 0.0f;
    for (int s = 0; s < HC; ++s) {
        const float * g = hc_gate_.data() + (size_t) s * E;
        const float * x = xn_.data() + (size_t) s * E;
        for (int e = 0; e < E; ++e) out[e] += x[e] * sigmoidf(g[e]);
    }
    for (int e = 0; e < E; ++e) out[e] /= (float) HC;
}

void Engine::ple_forward(SeqState & st, const std::vector<int32_t> & toks, int T, float * res) {
    const auto & c = model_->config();
    if (c.ple_n_heads <= 0) return;
    const int E = c.n_embd, H = c.hc_dim, HC = c.hc;
    const auto & ple_t = model_->info("per_layer_token_embd.weight");
    const uint64_t ple_row_bytes = tensor_row_bytes(ple_t.type, ple_t.ne[0]);
    const int ple_rows = (int) ple_t.ne[1];

    for (int t = 0; t < T; ++t) {
        const int32_t cur = toks[(size_t) t];
        const int32_t p1 = t >= 1 ? toks[(size_t) t - 1] : st.prev1;
        const int32_t p2 = t >= 2 ? toks[(size_t) t - 2] : (t >= 1 ? st.prev1 : st.prev2);
        int64_t ctxv[3] = {cur, c.ple_eos, c.ple_eos};
        bool cut = false;
        for (int s = 1; s < c.ple_ngram; ++s) {
            const int32_t tprev = s == 1 ? p1 : p2;
            if (cut || tprev < 0 || tprev == c.ple_eos) {
                cut = true;
                ctxv[s] = c.ple_eos;
            } else {
                ctxv[s] = tprev;
            }
        }
        for (int n = 2; n <= c.ple_ngram; ++n) {
            uint64_t mixed = (uint64_t) ctxv[0] * c.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctxv[j] * c.ple_mult[j];
            const int base = (n - 2) * c.ple_heads_per_ngram;
            for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
                const int h = base + g;
                const int64_t row = (int64_t) (mixed % c.ple_vocab[h]) + c.ple_off[h];
                if (row < 0 || row >= ple_rows) fail("PLE hash row out of range");
                float * dst = ple_emb_.data() + (size_t) t * (c.ple_n_heads * c.ple_head_dim) +
                              (size_t) h * c.ple_head_dim;
                quant::dequant_row(ple_t.type, ple_t.data + (size_t) row * ple_row_bytes, dst, c.ple_head_dim);
            }
        }
    }

    const MatView key_w = model_->mat("blk." + std::to_string(c.ple_layer) + ".ple_key.weight");
    const MatView val_w = model_->mat("blk." + std::to_string(c.ple_layer) + ".ple_value.weight");
    quant::matmul(key_w.type, key_w.data, key_w.n_in, key_w.n_out, ple_emb_.data(), ple_key_.data(), T, *pool_);
    quant::matmul(val_w.type, val_w.data, val_w.n_in, val_w.n_out, ple_emb_.data(), ple_val_.data(), T, *pool_);

    const std::string p = "blk." + std::to_string(c.ple_layer) + ".";
    const float * nk = model_->f32(p + "ple_norm_key.weight");
    const float * nq = model_->f32(p + "ple_norm_query.weight");
    const float * nc = model_->f32(p + "ple_norm_conv.weight");
    const MatView conv_w = model_->mat(p + "ple_conv1d.weight");

    std::vector<float> key_norm((size_t) H), query((size_t) H), normed((size_t) H), conv_out((size_t) H);
    const int hist = (c.ple_conv - 1) * c.ple_ngram;
    for (int t = 0; t < T; ++t) {
        const float * key = ple_key_.data() + (size_t) t * H;
        const float * val = ple_val_.data() + (size_t) t * E;
        float * gated = ple_gated_.data() + (size_t) t * H;
        for (int s = 0; s < HC; ++s) {
            rms_norm(key + (size_t) s * E, nk + (size_t) s * E, E, c.eps, key_norm.data() + (size_t) s * E);
            rms_norm(res + (size_t) t * H + (size_t) s * E, nq + (size_t) s * E, E, c.eps,
                     query.data() + (size_t) s * E);
            double dot = 0.0;
            for (int e = 0; e < E; ++e) dot += (double) key_norm[(size_t) s * E + e] * query[(size_t) s * E + e];
            const float sv = (float) (dot / std::sqrt((double) E));
            const float mag = std::sqrt(std::max(std::fabs(sv), 1e-6f));
            const float gate = sigmoidf((sv >= 0 ? 1.0f : -1.0f) * mag);
            for (int e = 0; e < E; ++e) gated[(size_t) s * E + e] = val[e] * gate;
            rms_norm(gated + (size_t) s * E, nc + (size_t) s * E, E, c.eps, normed.data() + (size_t) s * E);
        }

        // Depthwise causal conv, dilation = n-gram size. `ple_conv1d` is
        // [kernel, hc_dim]; column k taps x[t - (kernel-1-k)*dilation].
        const size_t cw_esz = (size_t) tensor_row_bytes(conv_w.type, 1);
        for (int e = 0; e < H; ++e) {
            float acc = 0.0f;
            for (int k = 0; k < c.ple_conv; ++k) {
                const int tap = hist - (c.ple_conv - 1 - k) * c.ple_ngram;
                const float x = tap == hist ? normed[(size_t) e] : st.ple_hist[(size_t) tap * H + e];
                float wv = 0.0f;
                quant::dequant_row(conv_w.type, conv_w.data + ((size_t) e * c.ple_conv + k) * cw_esz, &wv, 1);
                acc += x * wv;
            }
            conv_out[(size_t) e] = siluf(acc);
        }
        for (int s = 0; s < HC; ++s) {
            float * r = res + (size_t) t * H + (size_t) s * E;
            for (int e = 0; e < E; ++e) {
                r[e] += gated[(size_t) s * E + e] + conv_out[(size_t) s * E + e];
            }
        }
        // shift history: [x_{t-9}..x_{t-1}] -> drop oldest, append current
        std::memmove(st.ple_hist.data(), st.ple_hist.data() + H, (size_t) (hist - 1) * H * sizeof(float));
        std::memcpy(st.ple_hist.data() + (size_t) (hist - 1) * H, normed.data(), (size_t) H * sizeof(float));
    }
}

void Engine::gdn_forward(SeqState & st, int il, const float * mixed, int T, float * block) {
    const auto & c = model_->config();
    const int E = c.n_embd;
    const std::string p = "blk." + std::to_string(il) + ".";
    const MatView wqkv = model_->mat(p + "attn_qkv_gate.weight");
    const MatView wba = model_->mat(p + "ssm_beta_alpha.weight");
    const MatView wout = model_->mat(p + "ssm_out.weight");
    const auto & conv_t = model_->info(p + "ssm_conv1d.weight");
    const float * conv_w = model_->f32(p + "ssm_conv1d.weight");
    const float * ssm_a = model_->f32(p + "ssm_a");
    const float * ssm_dt = model_->f32(p + "ssm_dt.bias");
    const float * ssm_norm = model_->f32(p + "ssm_norm.weight");
    const int K = c.ssm_state;
    const int HK = c.ssm_groups;
    const int HV = c.ssm_dt_rank;
    const int key_dim = K * HK;
    const int value_dim = K * HV;
    const int conv_ch = key_dim * 2 + value_dim;

    quant::matmul(wqkv.type, wqkv.data, wqkv.n_in, wqkv.n_out, mixed, qkv_.data(), T, *pool_);
    quant::matmul(wba.type, wba.data, wba.n_in, wba.n_out, mixed, tmp2_.data(), T, *pool_);

    std::vector<float> beta((size_t) HV), gate((size_t) HV);
    for (int t = 0; t < T; ++t) {
        const float * qkv = qkv_.data() + (size_t) t * wqkv.n_out;
        // qkv row layout: q (key_dim), k (key_dim), v (value_dim), z (value_dim)
        const float * xqkv = qkv;
        const float * z = qkv + (size_t) (2 * key_dim + value_dim);
        float * conv_out = tok_conv_.data();
        for (int ch = 0; ch < conv_ch; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < c.ssm_conv; ++k) {
                const float x = k == c.ssm_conv - 1 ? xqkv[ch] : st.conv[il][(size_t) k * conv_ch + ch];
                acc += x * conv_w[(size_t) ch * c.ssm_conv + k];
            }
            conv_out[ch] = siluf(acc);
        }
        // shift conv history
        std::memmove(st.conv[il].data(), st.conv[il].data() + conv_ch,
                     (size_t) (c.ssm_conv - 2) * conv_ch * sizeof(float));
        std::memcpy(st.conv[il].data() + (size_t) (c.ssm_conv - 2) * conv_ch, xqkv,
                     (size_t) conv_ch * sizeof(float));

        float * q = conv_out;
        float * k = conv_out + key_dim;
        float * v = conv_out + 2 * key_dim;

        // L2-normalize q/k heads in place.
        for (int h = 0; h < HK; ++h) {
            l2_norm_head(q + (size_t) h * K, K, c.eps, q + (size_t) h * K);
            l2_norm_head(k + (size_t) h * K, K, c.eps, k + (size_t) h * K);
        }

        const float * ba = tmp2_.data() + (size_t) t * wba.n_out;
        for (int h = 0; h < HV; ++h) {
            beta[h] = sigmoidf(ba[h]);
            gate[h] = softplusf(ba[HV + h] + ssm_dt[h]) * ssm_a[h];
        }

        float * out = gdn_out_.data() + (size_t) t * value_dim;
        const auto update_head = [&](int64_t hv) {
            const int hk = hv % HK;
            float * M = st.gdn[il].data() + (size_t) hv * K * K;
            const float decay = std::expf(gate[hv]);
            const float b = beta[hv];
            const float * vh = v + (size_t) hv * K;
            const float * qh = q + (size_t) hk * K;
            const float * kh = k + (size_t) hk * K;
            for (int j = 0; j < K; ++j) {
                float * row = M + (size_t) j * K;
                for (int i = 0; i < K; ++i) row[i] *= decay;
                float dot = 0.0f;
                for (int i = 0; i < K; ++i) dot += row[i] * kh[i];
                const float d = (vh[j] - dot) * b;
                for (int i = 0; i < K; ++i) row[i] += d * kh[i];
                dot = 0.0f;
                for (int i = 0; i < K; ++i) dot += row[i] * qh[i];
                out[(size_t) hv * K + j] = dot / std::sqrt((float) K);
            }
        };
        if (parallel_gdn_decode_ && T == 1) {
            pool_->parallel_for(HV, update_head);
        } else {
            for (int hv = 0; hv < HV; ++hv) update_head(hv);
        }
        // gated RMS over each v head, then sigmoid(z)
        for (int hv = 0; hv < HV; ++hv) {
            float * o = out + (size_t) hv * K;
            rms_norm(o, ssm_norm, K, c.eps, tok_z_.data());
            const float * zh = z + (size_t) hv * K;
            for (int j = 0; j < K; ++j) o[j] = tok_z_[j] * sigmoidf(zh[j]);
        }
    }
    quant::matmul(wout.type, wout.data, wout.n_in, wout.n_out, gdn_out_.data(), block, T, *pool_);
    (void) conv_t;
}

void Engine::qsa_forward(SeqState & st, int il, const std::vector<int32_t> & toks, const float * mixed, int T, float * block) {
    const auto & c = model_->config();
    const int E = c.n_embd;
    const int HD = c.head_dim;
    const int H = c.n_head;
    const int HKV = c.n_head_kv;
    const int group = H / HKV;
    const std::string p = "blk." + std::to_string(il) + ".";

    const MatView wq = model_->mat(p + "attn_q.weight");
    const MatView wk = model_->mat(p + "attn_k.weight");
    const MatView wv = model_->mat(p + "attn_v.weight");
    const MatView wo = model_->mat(p + "attn_output.weight");
    const MatView iq = model_->mat(p + "indexer.q_proj.weight");
    const MatView ik = model_->mat(p + "indexer.k_proj.weight");
    const float * qn = model_->f32(p + "attn_q_norm.weight");
    const float * kn = model_->f32(p + "attn_k_norm.weight");
    const float * iqn = model_->f32(p + "indexer.q_norm.weight");
    const float * ikn = model_->f32(p + "indexer.k_norm.weight");

    quant::matmul(wq.type, wq.data, wq.n_in, wq.n_out, mixed, qraw_.data(), T, *pool_);
    quant::matmul(wk.type, wk.data, wk.n_in, wk.n_out, mixed, kraw_.data(), T, *pool_);
    quant::matmul(wv.type, wv.data, wv.n_in, wv.n_out, mixed, vraw_.data(), T, *pool_);
    quant::matmul(iq.type, iq.data, iq.n_in, iq.n_out, mixed, idxq_.data(), T, *pool_);
    quant::matmul(ik.type, ik.data, ik.n_in, ik.n_out, mixed, idxk_.data(), T, *pool_);

    const float scale = c.attn_scale > 0 ? c.attn_scale : 1.0f / std::sqrt((float) HD);
    const int kpool = c.kpool;
    const int top_pools = std::min(c.idx_top_k / kpool, st.ctx / kpool + 1);

    for (int t = 0; t < T; ++t) {
        const int pos = st.pos + t;
        if (pos >= st.ctx) fail(fmt("context overflow: pos=%d ctx=%d", pos, st.ctx));
        const float * qrow = qraw_.data() + (size_t) t * (H * HD * 2);
        const float * krow = kraw_.data() + (size_t) t * (HKV * HD);
        const float * vrow = vraw_.data() + (size_t) t * (HKV * HD);
        const float * iqrow = idxq_.data() + (size_t) t * (c.idx_heads * c.idx_dim);
        const float * ikrow = idxk_.data() + (size_t) t * c.idx_dim;

        for (int h = 0; h < H; ++h) {
            std::memcpy(tok_q_.data() + (size_t) h * HD, qrow + (size_t) h * HD * 2, (size_t) HD * sizeof(float));
            std::memcpy(tok_gate_.data() + (size_t) h * HD, qrow + (size_t) h * HD * 2 + HD, (size_t) HD * sizeof(float));
            rms_norm(tok_q_.data() + (size_t) h * HD, qn, HD, c.eps, tok_q_.data() + (size_t) h * HD);
        }
        apply_rope(tok_q_.data(), H, HD, pos);
        for (int h = 0; h < HKV; ++h) {
            std::memcpy(tok_k_.data() + (size_t) h * HD, krow + (size_t) h * HD, (size_t) HD * sizeof(float));
            rms_norm(tok_k_.data() + (size_t) h * HD, kn, HD, c.eps, tok_k_.data() + (size_t) h * HD);
        }
        apply_rope(tok_k_.data(), HKV, HD, pos);
        std::memcpy(st.k[il].data() + (size_t) pos * HKV * HD, tok_k_.data(), (size_t) HKV * HD * sizeof(float));
        std::memcpy(st.v[il].data() + (size_t) pos * HKV * HD, vrow, (size_t) HKV * HD * sizeof(float));

        for (int h = 0; h < c.idx_heads; ++h) {
            std::memcpy(tok_idxq_.data() + (size_t) h * c.idx_dim, iqrow + (size_t) h * c.idx_dim,
                        (size_t) c.idx_dim * sizeof(float));
            rms_norm(tok_idxq_.data() + (size_t) h * c.idx_dim, iqn, c.idx_dim, c.eps,
                     tok_idxq_.data() + (size_t) h * c.idx_dim);
        }
        apply_rope(tok_idxq_.data(), c.idx_heads, c.idx_dim, pos);

        // raw indexer key (no norm/rope) goes into the cache
        std::memcpy(st.idx_k[il].data() + (size_t) pos * c.idx_dim, ikrow, (size_t) c.idx_dim * sizeof(float));

        // complete a block -> pooled key = mean(raw) normed and rotated at the
        // block's first position
        if ((pos + 1) % kpool == 0) {
            const int blk = pos / kpool;
            float pooled[128];
            std::fill(pooled, pooled + c.idx_dim, 0.0f);
            for (int j = 0; j < kpool; ++j) {
                const float * r = st.idx_k[il].data() + (size_t) (pos - kpool + 1 + j) * c.idx_dim;
                for (int d = 0; d < c.idx_dim; ++d) pooled[d] += r[d];
            }
            for (int d = 0; d < c.idx_dim; ++d) pooled[d] /= (float) kpool;
            rms_norm(pooled, ikn, c.idx_dim, c.eps, pooled);
            apply_rope(pooled, 1, c.idx_dim, pos - kpool + 1);
            std::memcpy(st.idx_pool[il].data() + (size_t) blk * c.idx_dim, pooled,
                        (size_t) c.idx_dim * sizeof(float));
        }

        const int n_pool = (pos + 1) / kpool;
        const int tail_start = n_pool * kpool;
        int n_sel = 0;
        if (n_pool > 0) {
            const int ntop = std::min(n_pool, top_pools);
            for (int pp = 0; pp < n_pool; ++pp) {
                const float * pk = st.idx_pool[il].data() + (size_t) pp * c.idx_dim;
                float score = 0.0f;
                for (int h = 0; h < c.idx_heads; ++h) {
                    const float * qh = tok_idxq_.data() + (size_t) h * c.idx_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < c.idx_dim; ++d) dot += qh[d] * pk[d];
                    score += std::max(dot, 0.0f);
                }
                tok_score_[pp] = score / std::sqrt((float) c.idx_dim);
            }
            std::iota(top_idx_.begin(), top_idx_.begin() + n_pool, 0);
            std::partial_sort(top_idx_.begin(), top_idx_.begin() + ntop, top_idx_.begin() + n_pool,
                              [&](int a, int b) { return tok_score_[a] > tok_score_[b]; });
            for (int i = 0; i < ntop; ++i) {
                const int pp = top_idx_[i];
                for (int j = 0; j < kpool; ++j) sel_cells_[n_sel++] = pp * kpool + j;
            }
        }
        for (int cell = tail_start; cell <= pos; ++cell) sel_cells_[n_sel++] = cell;

        // dense GQA over selected cells
        for (int h = 0; h < H; ++h) {
            const int hv = h / group;
            const float * qh = tok_q_.data() + (size_t) h * HD;
            float maxs = -INFINITY;
            for (int si = 0; si < n_sel; ++si) {
                const float * kg = st.k[il].data() + ((size_t) sel_cells_[si] * HKV + hv) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qh[d] * kg[d];
                const float sc = dot * scale;
                tok_score_[si] = sc;
                if (sc > maxs) maxs = sc;
            }
            double sum = 0.0;
            for (int si = 0; si < n_sel; ++si) {
                tok_score_[si] = std::expf(tok_score_[si] - maxs);
                sum += tok_score_[si];
            }
            const float inv = (float) (1.0 / sum);
            float * out = tok_out_.data() + (size_t) h * HD;
            std::fill(out, out + HD, 0.0f);
            for (int si = 0; si < n_sel; ++si) {
                const float w = tok_score_[si] * inv;
                const float * vg = st.v[il].data() + ((size_t) sel_cells_[si] * HKV + hv) * HD;
                for (int d = 0; d < HD; ++d) out[d] += w * vg[d];
            }
            const float * gh = tok_gate_.data() + (size_t) h * HD;
            for (int d = 0; d < HD; ++d) out[d] *= sigmoidf(gh[d]);
        }
        std::memcpy(z_.data() + (size_t) t * (H * HD), tok_out_.data(),
                    (size_t) (H * HD) * sizeof(float));
    }
    quant::matmul(wo.type, wo.data, wo.n_in, wo.n_out, z_.data(), block, T, *pool_);
}

void Engine::moe_forward(int il, const float * mixed, int T, float * out) {
    const auto & c = model_->config();
    const int E = c.n_embd;
    const std::string p = "blk." + std::to_string(il) + ".";
    const MatView gate_inp = model_->mat(p + "ffn_gate_inp.weight");
    const MatView gate_up_shexp = model_->mat(p + "ffn_gate_shexp.weight");
    const MatView up_shexp = model_->mat(p + "ffn_up_shexp.weight");
    const MatView down_shexp = model_->mat(p + "ffn_down_shexp.weight");
    const float * gate_shexp = model_->f32(p + "ffn_gate_inp_shexp.weight");

    quant::matmul(gate_inp.type, gate_inp.data, gate_inp.n_in, gate_inp.n_out, mixed, router_.data(), T, *pool_);
    for (int t = 0; t < T; ++t) {
        float * r = router_.data() + (size_t) t * c.n_expert;
        softmax_inplace(r, c.n_expert);
        std::vector<int32_t> idx(c.n_expert);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + c.n_expert_used, idx.end(),
                          [&](int a, int b) { return r[a] > r[b]; });
        float sum = 0.0f;
        for (int i = 0; i < c.n_expert_used; ++i) sum += r[idx[i]];
        const float inv = sum > 0 ? 1.0f / sum : 0.0f;
        for (int i = 0; i < c.n_expert_used; ++i) {
            const int e = idx[i];
            const float w = r[e] * inv;
            expert_tokens_[e].push_back(t);
            expert_weights_[e].push_back(w);
        }
    }

    // shared expert
    quant::matmul(gate_up_shexp.type, gate_up_shexp.data, gate_up_shexp.n_in, gate_up_shexp.n_out,
                  mixed, gate_.data(), T, *pool_);
    quant::matmul(up_shexp.type, up_shexp.data, up_shexp.n_in, up_shexp.n_out, mixed, up_.data(), T, *pool_);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < c.n_ff_shexp; ++i) {
            const float g = gate_[(size_t) t * c.n_ff_shexp + i];
            act_[(size_t) t * c.n_ff_shexp + i] = siluf(g) * up_[(size_t) t * c.n_ff_shexp + i];
        }
    }
    quant::matmul(down_shexp.type, down_shexp.data, down_shexp.n_in, down_shexp.n_out,
                  act_.data(), out, T, *pool_);
    for (int t = 0; t < T; ++t) {
        float sg = 0.0f;
        for (int e = 0; e < E; ++e) sg += mixed[(size_t) t * E + e] * gate_shexp[e];
        sg = sigmoidf(sg);
        for (int e = 0; e < E; ++e) out[(size_t) t * E + e] *= sg;
    }

    if (T == 1 && E == 2048 && c.n_ff_exp == 512 && c.n_expert == 256 &&
        c.n_expert_used == 8 && (cpu_routed_moe_ || metal_plugin_moe_decode_available())) {
        const auto & g = model_->info(p + "ffn_gate_exps.weight");
        const auto & u = model_->info(p + "ffn_up_exps.weight");
        const auto & d = model_->info(p + "ffn_down_exps.weight");
        const auto shape_matches = [](const TensorInfo & t, unsigned in, unsigned rows) {
            return t.n_dims == 3 && t.ne[0] == in && t.ne[1] == rows && t.ne[2] == 256;
        };
        if (shape_matches(g, 2048, 512) && shape_matches(u, 2048, 512) && shape_matches(d, 512, 2048)) {
            const qwen4_moe_tensor tensors[] = {{g.type, g.data}, {u.type, u.data}, {d.type, d.data}};
            uint32_t ids[8];
            float weights[8];
            size_t selected = 0;
            for (int e = 0; e < c.n_expert; ++e) {
                if (!expert_tokens_[e].empty()) {
                    ids[selected] = e;
                    weights[selected++] = expert_weights_[e][0];
                }
            }
            if (selected == 8 &&
                (cpu_routed_moe_ ? ggml_cpu_moe_decode(tensors, ids, weights, mixed, out, *pool_)
                                 : metal_plugin_moe_decode(tensors, ids, weights, mixed, out))) {
                for (const auto e : ids) {
                    expert_tokens_[e].clear();
                    expert_weights_[e].clear();
                }
                return;
            }
        }
    }

    // routed experts, grouped by expert so each weight block is read once
    std::vector<float> xbuf((size_t) cap_t_ * E);
    for (int e = 0; e < c.n_expert; ++e) {
        auto & toks = expert_tokens_[e];
        if (toks.empty()) continue;
        const int Te = (int) toks.size();
        for (int i = 0; i < Te; ++i) {
            std::memcpy(xbuf.data() + (size_t) i * E, mixed + (size_t) toks[i] * E, (size_t) E * sizeof(float));
        }
        const MatView wg = model_->expert(p + "ffn_gate_exps.weight", e);
        const MatView wu = model_->expert(p + "ffn_up_exps.weight", e);
        const MatView wd = model_->expert(p + "ffn_down_exps.weight", e);
        quant::matmul(wg.type, wg.data, wg.n_in, wg.n_out, xbuf.data(), gate_.data(), Te, *pool_);
        quant::matmul(wu.type, wu.data, wu.n_in, wu.n_out, xbuf.data(), up_.data(), Te, *pool_);
        for (int i = 0; i < Te; ++i) {
            for (int j = 0; j < c.n_ff_exp; ++j) {
                act_[(size_t) i * c.n_ff_exp + j] = siluf(gate_[(size_t) i * c.n_ff_exp + j]) *
                                                    up_[(size_t) i * c.n_ff_exp + j];
            }
        }
        quant::matmul(wd.type, wd.data, wd.n_in, wd.n_out, act_.data(), down_.data(), Te, *pool_);
        for (int i = 0; i < Te; ++i) {
            const float w = expert_weights_[e][i];
            float * o = out + (size_t) toks[i] * E;
            const float * d = down_.data() + (size_t) i * E;
            for (int j = 0; j < E; ++j) o[j] += w * d[j];
        }
        toks.clear();
        expert_weights_[e].clear();
    }
}

void Engine::forward(SeqState & st, const std::vector<int32_t> & tokens, float * logits, bool want_logits) {
    const int T = (int) tokens.size();
    if (T <= 0) return;
    if (T > cap_t_) ensure_scratch(T);
    const auto & c = model_->config();
    const int E = c.n_embd, H = c.hc_dim, HC = c.hc;
    if (st.pos + T > st.ctx) fail(fmt("context limit reached (%d + %d > %d)", st.pos, T, st.ctx));
    const bool prof = std::getenv("QWEN4_PROFILE") != nullptr;
    double p_ple = 0, p_hc = 0, p_gdn = 0, p_qsa = 0, p_moe = 0, p_head = 0;
    Stopwatch pt;

    const auto & emb_t = model_->info("token_embd.weight");
    const uint64_t emb_row = tensor_row_bytes(emb_t.type, emb_t.ne[0]);
    std::vector<float> emb((size_t) E);
    for (int t = 0; t < T; ++t) {
        const int32_t tok = tokens[(size_t) t];
        if (tok < 0 || tok >= c.n_vocab) fail(fmt("token id out of range: %d", tok));
        quant::dequant_row(emb_t.type, emb_t.data + (size_t) tok * emb_row, emb.data(), E);
        for (int s = 0; s < HC; ++s) {
            std::memcpy(res_.data() + (size_t) t * H + (size_t) s * E, emb.data(), (size_t) E * sizeof(float));
        }
    }

    for (int il = 0; il < c.n_layer; ++il) {
        if (il == c.ple_layer) {
            if (prof) pt.reset();
            ple_forward(st, tokens, T, res_.data());
            if (prof) p_ple += pt.seconds();
        }

        std::vector<float> inject((size_t) T * HC);
        if (prof) pt.reset();
        hc_mix("blk." + std::to_string(il) + ".hc_attn", res_.data(), T, mixed_.data(), inject.data());
        if (prof) p_hc += pt.seconds();
        if (prof) pt.reset();
        if (c.recr(il)) gdn_forward(st, il, mixed_.data(), T, block_.data());
        else qsa_forward(st, il, tokens, mixed_.data(), T, block_.data());
        if (prof) { if (c.recr(il)) p_gdn += pt.seconds(); else p_qsa += pt.seconds(); }
        hc_combine(res_.data(), block_.data(), inject.data(), T);

        inject.assign((size_t) T * HC, 0.0f);
        if (prof) pt.reset();
        hc_mix("blk." + std::to_string(il) + ".hc_ffn", res_.data(), T, mixed_.data(), inject.data());
        if (prof) p_hc += pt.seconds();
        if (prof) pt.reset();
        moe_forward(il, mixed_.data(), T, block_.data());
        if (prof) p_moe += pt.seconds();
        hc_combine(res_.data(), block_.data(), inject.data(), T);
    }

    if (want_logits) {
        if (prof) pt.reset();
        head_mix(res_.data() + (size_t) (T - 1) * H, final_.data());
        const MatView out_w = model_->mat("output.weight");
        quant::matmul(out_w.type, out_w.data, out_w.n_in, out_w.n_out, final_.data(), logits, 1, *pool_);
        if (prof) p_head += pt.seconds();
    }
    if (prof) {
        std::fprintf(stderr, "profile T=%d: ple %.1f hc %.1f gdn %.1f qsa %.1f moe %.1f head %.1f ms\n",
                     T, p_ple * 1000, p_hc * 1000, p_gdn * 1000, p_qsa * 1000, p_moe * 1000, p_head * 1000);
    }

    if (T == 1) {
        st.prev2 = st.prev1;
        st.prev1 = tokens[0];
    } else {
        st.prev2 = tokens[(size_t) T - 2];
        st.prev1 = tokens[(size_t) T - 1];
    }
    st.pos += T;
}

void Engine::prefill(SeqState & st, const std::vector<int32_t> & prompt, float * logits,
                     const std::function<bool()> & cancelled) {
    if (prompt.empty()) fail("empty prompt");
    Stopwatch sw;
    const int chunk = std::max(1, opts_.prefill_chunk);
    size_t i = 0;
    while (i < prompt.size()) {
        if (cancelled && cancelled()) break;
        const int n = (int) std::min<size_t>((size_t) chunk, prompt.size() - i);
        std::vector<int32_t> part(prompt.begin() + (long) i, prompt.begin() + (long) i + n);
        const bool last = i + n >= prompt.size();
        forward(st, part, logits, last);
        i += (size_t) n;
    }
    st.n_prompt = (int) prompt.size();
    st.prompt_ms = sw.seconds() * 1000.0;
}

void Engine::decode_one(SeqState & st, int32_t token, float * logits) {
    Stopwatch sw;
    std::vector<int32_t> one{token};
    forward(st, one, logits, true);
    st.n_decode++;
    st.decode_ms += sw.seconds() * 1000.0;
}

std::string Engine::backend_name() const {
    std::string s = cpu_fast_ ? "cpu+ggml-kernels" : "cpu-reference";
    if (metal_enabled_) s += "+metal-plugin";
    return s;
}

// ---------------------------------------------------------------------------
// generation

namespace {

void append_utf8_safe(std::string & pending, std::string & out) {
    // Emit only complete UTF-8 sequences; keep a possible partial tail.
    size_t i = 0;
    size_t last = 0;
    while (i < pending.size()) {
        const unsigned char c = (unsigned char) pending[i];
        int len = 1;
        if ((c & 0x80) == 0) len = 1;
        else if ((c & 0xe0) == 0xc0) len = 2;
        else if ((c & 0xf0) == 0xe0) len = 3;
        else if ((c & 0xf8) == 0xf0) len = 4;
        else { i++; last = i; continue; }
        if (i + (size_t) len > pending.size()) break;
        i += (size_t) len;
        last = i;
    }
    out.append(pending.data(), last);
    pending.erase(0, last);
}

} // namespace

GenerateResult generate(Engine & engine, SeqState & st, const std::vector<int32_t> & prompt,
                        const SamplingParams & sp, const Tokenizer & tok,
                        const std::function<void(const TokenEvent &)> & on_event,
                        const std::atomic<bool> * cancelled) {
    GenerateResult res;
    res.prompt_tokens = (int) prompt.size();
    Stopwatch total;
    Stopwatch pf;
    engine.prefill(st, prompt, engine.logits_buffer(), [&] { return cancelled && cancelled->load(); });
    res.prefill_ms = pf.seconds() * 1000.0;
    if (cancelled && cancelled->load()) {
        res.finish_reason = "cancel";
        TokenEvent fin;
        fin.final = true;
        fin.finish_reason = res.finish_reason;
        fin.prompt_tokens = res.prompt_tokens;
        if (on_event) on_event(fin);
        return res;
    }

    std::vector<float> logits(engine.logits_buffer(), engine.logits_buffer() + engine.n_vocab());
    std::mt19937_64 rng(sp.seed);
    std::vector<int32_t> recent;
    std::string pending, emitted, full;
    bool first = true;

    for (int step = 0; step < sp.max_tokens; ++step) {
        if (cancelled && cancelled->load()) { res.finish_reason = "cancel"; break; }
        const int32_t token = sample_token(logits, sp, recent, rng);
        if (!sp.ignore_eos && token == tok.eos_id()) { res.finish_reason = "stop"; break; }
        res.tokens.push_back(token);
        recent.push_back(token);
        if ((int) recent.size() > std::max(1, sp.repeat_last_n)) recent.erase(recent.begin());

        std::string raw = tok.decode({token}, false);
        pending += raw;
        std::string delta;
        append_utf8_safe(pending, delta);
        full += delta;
        if (!delta.empty()) {
            TokenEvent ev;
            ev.token = token;
            ev.text = delta;
            ev.first = first;
            ev.completion_tokens = (int) res.tokens.size();
            ev.prompt_tokens = res.prompt_tokens;
            on_event(ev);
            first = false;
        }

        // stop strings
        bool stopped = false;
        for (const auto & s : sp.stop) {
            const auto p = full.find(s);
            if (p != std::string::npos) {
                res.finish_reason = "stop";
                stopped = true;
                break;
            }
        }
        if (stopped) break;

        if (step + 1 >= sp.max_tokens) { res.finish_reason = "length"; break; }
        engine.decode_one(st, token, logits.data());
    }
    if (res.finish_reason.empty()) res.finish_reason = "length";
    res.decode_ms = st.decode_ms;
    (void) total;

    if (!pending.empty()) {
        TokenEvent ev;
        ev.token = res.tokens.empty() ? -1 : res.tokens.back();
        ev.text = pending;
        ev.completion_tokens = (int) res.tokens.size();
        ev.prompt_tokens = res.prompt_tokens;
        if (on_event) on_event(ev);
        pending.clear();
    }

    TokenEvent fin;
    fin.final = true;
    fin.finish_reason = res.finish_reason;
    fin.prompt_tokens = res.prompt_tokens;
    fin.completion_tokens = (int) res.tokens.size();
    if (on_event) on_event(fin);
    return res;
}

} // namespace qwen4
