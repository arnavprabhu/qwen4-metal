// Qwen4-35B-A3B (`qwen4exp`) model description and weight addressing.
#pragma once

#include "qwen4/gguf.h"
#include "qwen4/tokenizer.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

struct MatView {
    const uint8_t * data = nullptr;
    uint32_t type = 0;
    int64_t n_in = 0;
    int64_t n_out = 0;
    int64_t stride = 0; // bytes per output row

    bool valid() const { return data != nullptr; }
};

struct ModelConfig {
    std::string arch;
    std::string name;
    int n_layer = 0;       // trunk layers (40)
    int n_layer_all = 0;   // includes MTP (41)
    int n_embd = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_rot = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    int hc = 0;
    int hc_lr = 0;
    int hc_dim = 0;
    int ssm_conv = 0;
    int ssm_state = 0;
    int ssm_groups = 0;
    int ssm_dt_rank = 0;
    int ssm_inner = 0;
    int idx_heads = 0;
    int idx_dim = 0;
    int idx_top_k = 0;
    int kpool = 0;
    int ple_layer = -1;
    int ple_ngram = 0;
    int ple_heads_per_ngram = 0;
    int ple_n_heads = 0;
    int ple_head_dim = 0;
    int ple_conv = 0;
    int ple_eos = -1;
    int ple_image = -1;
    float eps = 1e-6f;
    float rope_base = 1e7f;
    float attn_scale = 0.0f; // 0 => 1/sqrt(head_dim)
    std::array<bool, 64> is_recr{};
    std::array<int, 64> compress{};
    std::array<uint64_t, 3> ple_mult{};
    std::array<uint32_t, 16> ple_off{};
    std::array<uint32_t, 16> ple_vocab{};

    int n_embd_out() const { return hc * n_embd; }
    int n_gdn_heads() const { return ssm_dt_rank; }
    int n_gdn_k_heads() const { return ssm_groups; }
    bool recr(int il) const { return il >= 0 && il < (int) is_recr.size() && is_recr[il]; }
    bool full_attn(int il) const { return !recr(il); }
};

class Model {
public:
    Model() = default;
    ~Model() = default;

    void load(const std::string & path, int n_threads = 0);
    void close();

    const ModelConfig & config() const { return cfg_; }
    const GgufModel & gguf() const { return gguf_; }
    const Tokenizer & tokenizer() const { return tok_; }
    Tokenizer & tokenizer() { return tok_; }

    MatView mat(const std::string & name) const;
    MatView expert(const std::string & name, int e) const;
    const float * f32(const std::string & name) const;
    const uint8_t * raw(const std::string & name) const;
    const TensorInfo & info(const std::string & name) const;

    // Estimated resident weight bytes (mmap pages touched lazily by the OS).
    uint64_t weight_bytes() const { return weight_bytes_; }
    std::string describe() const;

private:
    GgufModel gguf_;
    Tokenizer tok_;
    ModelConfig cfg_;
    uint64_t weight_bytes_ = 0;
    std::string path_;
};

} // namespace qwen4
