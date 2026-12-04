// Qwen4 execution engine: hybrid KV/state, batched prefill, token decode.
#pragma once

#include "qwen4/model.h"
#include "qwen4/quant.h"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace qwen4 {

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.95f;
    int top_k = 20;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    int max_tokens = 512;
    bool ignore_eos = false;
    std::vector<std::string> stop;
};

struct EngineOptions {
    int n_threads = 0;
    int ctx = 16384;
    int max_seqs = 2;
    int prefill_chunk = 64;
    bool use_metal_plugin = false;
    std::string metal_lib;
    bool verbose = false;
};

struct TokenEvent {
    int32_t token = -1;
    std::string text;       // decoded delta
    bool first = false;
    bool final = false;
    std::string finish_reason; // stop, length, cancel
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

// Per-sequence hybrid state. Recurrent state is O(1) in context; QSA KV is
// O(context) and is allocated up-front from the engine's context limit.
struct SeqState {
    int id = 0;
    int ctx = 0;
    int pos = 0;
    int32_t prev1 = -1;
    int32_t prev2 = -1;

    // [n_layer][n_v_heads][state][state] for recurrent layers, empty otherwise.
    std::vector<std::vector<float>> gdn;
    // [n_layer][conv_kernel-1][channels]
    std::vector<std::vector<float>> conv;
    // [ple_hist][hc_dim]
    std::vector<float> ple_hist;

    // Per full-attention layer: K/V [ctx][n_kv][head_dim], indexer raw
    // [ctx][idx_dim], pooled [ceil(ctx/kpool)][idx_dim].
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;
    std::vector<std::vector<float>> idx_k;
    std::vector<std::vector<float>> idx_pool;

    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    int n_prompt = 0;
    int n_decode = 0;

    int64_t bytes() const;
    void reset();
};

class Engine {
public:
    Engine() = default;
    ~Engine();

    void init(Model * model, const EngineOptions & opts);
    void shutdown();

    SeqState make_state(int seq_id);
    void free_state(SeqState & st);

    // Process a chunk of tokens belonging to one sequence. State advances by
    // tokens.size(). If logits != nullptr, the final token's logits are written
    // (n_vocab floats).
    void forward(SeqState & st, const std::vector<int32_t> & tokens, float * logits, bool want_logits);

    // Convenience: prefill a prompt in chunks and return the final logits.
    void prefill(SeqState & st, const std::vector<int32_t> & prompt, float * logits,
                 const std::function<bool()> & cancelled = nullptr);

    void decode_one(SeqState & st, int32_t token, float * logits);

    const Model & model() const { return *model_; }
    const EngineOptions & options() const { return opts_; }
    int n_vocab() const { return model_->config().n_vocab; }
    int n_threads() const { return pool_ ? pool_->size() : 0; }
    float * logits_buffer() { return logits_.data(); }
    const float * logits_buffer() const { return logits_.data(); }

    std::string backend_name() const;

private:
    Model * model_ = nullptr;
    EngineOptions opts_;
    ThreadPool * pool_ = nullptr;
    std::unique_ptr<ThreadPool> pool_owner_;

    // Scratch buffers sized for prefill_chunk tokens.
    int cap_t_ = 0;
    std::vector<float> res_, xn_, mixed_, block_, lo_inject_, lo_, hc_gate_, hc_mix_;
    std::vector<float> tmp_, tmp2_, z_, gdn_out_, qkv_, qraw_, kraw_, vraw_;
    std::vector<float> idxq_, idxk_, ple_emb_, ple_key_, ple_val_, ple_gated_;
    std::vector<float> gate_, up_, act_, down_, moe_out_, router_;
    std::vector<float> final_, logits_;

    // Scratch used inside a single token.
    std::vector<float> tok_q_, tok_k_, tok_v_, tok_gate_, tok_out_, tok_sel_, tok_score_;
    std::vector<float> tok_idxq_, tok_z_, tok_conv_;
    std::vector<int32_t> sel_cells_;
    std::vector<int32_t> top_idx_;
    std::vector<float> top_val_;
    std::vector<int32_t> route_idx_;
    std::vector<float> route_w_;
    std::vector<std::vector<int32_t>> expert_tokens_;
    std::vector<std::vector<float>> expert_weights_;

    bool metal_enabled_ = false;
    bool cpu_fast_ = false;
    bool cpu_routed_moe_ = false;
    bool parallel_gdn_decode_ = false;
    bool fused_hc_decode_ = false;

    void ensure_scratch(int T);
    void hc_mix(const std::string & prefix, const float * res, int T, float * mixed, float * inject, bool head = false);
    void hc_combine(float * res, const float * block, const float * inject, int T);
    void head_mix(const float * res_last, float * out);
    void ple_forward(SeqState & st, const std::vector<int32_t> & toks, int T, float * res);
    void gdn_forward(SeqState & st, int il, const float * mixed, int T, float * block);
    void qsa_forward(SeqState & st, int il, const std::vector<int32_t> & toks, const float * mixed, int T, float * block);
    void moe_forward(int il, const float * mixed, int T, float * out);
    void apply_rope(float * v, int n_heads, int head_dim, int pos) const;
    void rms_norm(const float * x, const float * w, int n, float eps, float * y) const;
    void l2_norm_head(const float * x, int n, float eps, float * y) const;
};

// Streaming generation helper used by the HTTP server.
struct GenerateResult {
    std::vector<int32_t> tokens;
    std::string finish_reason;
    int prompt_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

GenerateResult generate(Engine & engine, SeqState & st, const std::vector<int32_t> & prompt,
                        const SamplingParams & sp, const Tokenizer & tok,
                        const std::function<void(const TokenEvent &)> & on_event,
                        const std::atomic<bool> * cancelled = nullptr);

} // namespace qwen4
