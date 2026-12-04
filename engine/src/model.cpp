#include "qwen4/model.h"

#include <cinttypes>
#include <cstring>

namespace qwen4 {

namespace {

const GgufValue * md(const GgufModel & g, const char * key) { return g.get(key); }

int64_t get_i(const GgufModel & g, const char * key, int64_t fallback) {
    const auto * v = md(g, key);
    return v ? v->as_i64() : fallback;
}

float get_f(const GgufModel & g, const char * key, float fallback) {
    const auto * v = md(g, key);
    return v ? (float) v->as_f64() : fallback;
}

std::vector<int64_t> get_arr(const GgufModel & g, const char * key) {
    const auto * v = md(g, key);
    return v ? v->as_i64_vec() : std::vector<int64_t>{};
}

} // namespace

void Model::load(const std::string & path, int n_threads) {
    (void) n_threads;
    path_ = path;
    const auto shards = resolve_model_shards(path);
    gguf_.open(shards);

    const auto * arch = gguf_.get("general.architecture");
    if (!arch) fail("GGUF has no general.architecture");
    cfg_.arch = arch->as_str();
    if (cfg_.arch != "qwen4exp") {
        fail(fmt("unsupported architecture '%s': this engine implements qwen4exp only", cfg_.arch.c_str()));
    }
    const auto * nm = gguf_.get("general.name");
    cfg_.name = nm ? nm->as_str() : "Qwen4";

    cfg_.n_layer_all = (int) get_i(gguf_, "qwen4exp.block_count", 0);
    cfg_.n_layer = (int) get_i(gguf_, "qwen4exp.nextn_predict_layers", 0) > 0 ? cfg_.n_layer_all - 1 : cfg_.n_layer_all;
    cfg_.n_embd = (int) get_i(gguf_, "qwen4exp.embedding_length", 0);
    cfg_.n_head = (int) get_i(gguf_, "qwen4exp.attention.head_count", 0);
    cfg_.n_head_kv = (int) get_i(gguf_, "qwen4exp.attention.head_count_kv", 0);
    cfg_.head_dim = (int) get_i(gguf_, "qwen4exp.attention.key_length", 0);
    cfg_.n_rot = (int) get_i(gguf_, "qwen4exp.rope.dimension_count", 0);
    cfg_.n_expert = (int) get_i(gguf_, "qwen4exp.expert_count", 0);
    cfg_.n_expert_used = (int) get_i(gguf_, "qwen4exp.expert_used_count", 0);
    cfg_.n_ff_exp = (int) get_i(gguf_, "qwen4exp.expert_feed_forward_length", 0);
    cfg_.n_ff_shexp = (int) get_i(gguf_, "qwen4exp.expert_shared_feed_forward_length", 0);
    cfg_.hc = (int) get_i(gguf_, "qwen4exp.hyper_connection.count", 0);
    cfg_.hc_lr = (int) get_i(gguf_, "qwen4exp.hyper_connection.low_rank", 0);
    cfg_.hc_dim = cfg_.hc * cfg_.n_embd;
    cfg_.ssm_conv = (int) get_i(gguf_, "qwen4exp.ssm.conv_kernel", 0);
    cfg_.ssm_state = (int) get_i(gguf_, "qwen4exp.ssm.state_size", 0);
    cfg_.ssm_groups = (int) get_i(gguf_, "qwen4exp.ssm.group_count", 0);
    cfg_.ssm_dt_rank = (int) get_i(gguf_, "qwen4exp.ssm.time_step_rank", 0);
    cfg_.ssm_inner = (int) get_i(gguf_, "qwen4exp.ssm.inner_size", 0);
    cfg_.idx_heads = (int) get_i(gguf_, "qwen4exp.attention.indexer.head_count", 0);
    cfg_.idx_dim = (int) get_i(gguf_, "qwen4exp.attention.indexer.key_length", 0);
    cfg_.idx_top_k = (int) get_i(gguf_, "qwen4exp.attention.indexer.top_k", 0);
    cfg_.eps = get_f(gguf_, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.rope_base = get_f(gguf_, "qwen4exp.rope.freq_base", 1e7f);
    cfg_.attn_scale = get_f(gguf_, "qwen4exp.attention.scale", 0.0f);

    const auto recr = get_arr(gguf_, "qwen4exp.attention.recurrent_layers");
    if (!recr.empty()) {
        if ((int) recr.size() < cfg_.n_layer_all) fail("recurrent_layers shorter than block_count");
        for (int i = 0; i < cfg_.n_layer_all && i < 64; ++i) cfg_.is_recr[i] = recr[i] != 0;
    } else {
        const int interval = (int) get_i(gguf_, "qwen4exp.full_attention_interval", 4);
        for (int i = 0; i < cfg_.n_layer; ++i) cfg_.is_recr[i] = ((i + 1) % interval != 0);
    }
    const auto cr = get_arr(gguf_, "qwen4exp.attention.compress_ratios");
    int kpool = 0;
    for (int i = 0; i < cfg_.n_layer_all && i < 64; ++i) {
        const int r = i < (int) cr.size() ? (int) cr[i] : 0;
        cfg_.compress[i] = r;
        if (r > 0) {
            if (kpool && r != kpool) fail("QSA layers use different compress ratios");
            kpool = r;
        }
    }
    cfg_.kpool = kpool;
    if (kpool <= 1 || cfg_.idx_top_k % kpool != 0) {
        fail(fmt("bad QSA pool: ratio=%d top_k=%d", kpool, cfg_.idx_top_k));
    }

    const auto pls = get_arr(gguf_, "qwen4exp.ple.layers");
    if (!pls.empty()) {
        if ((int) pls.size() != 1) fail("only one PLE layer is supported");
        cfg_.ple_layer = (int) pls[0];
        cfg_.ple_ngram = (int) get_i(gguf_, "qwen4exp.ple.ngram_size", 3);
        cfg_.ple_heads_per_ngram = (int) get_i(gguf_, "qwen4exp.ple.heads_per_ngram", 8);
        cfg_.ple_conv = (int) get_i(gguf_, "qwen4exp.ple.conv_kernel", 4);
        cfg_.ple_eos = (int) get_i(gguf_, "qwen4exp.ple.eos_token_id", -1);
        cfg_.ple_image = (int) get_i(gguf_, "qwen4exp.ple.image_token_id", -1);
        cfg_.ple_head_dim = (int) get_i(gguf_, "qwen4exp.embedding_length_per_layer_input", 0);
        cfg_.ple_n_heads = (cfg_.ple_ngram - 1) * cfg_.ple_heads_per_ngram;
        if (cfg_.ple_n_heads <= 0 || cfg_.ple_n_heads > 16) fail("bad PLE head count");
        const auto mult = get_arr(gguf_, "qwen4exp.ple.layer_multipliers");
        const auto offs = get_arr(gguf_, "qwen4exp.ple.head_offsets");
        const auto vocs = get_arr(gguf_, "qwen4exp.ple.head_vocab_sizes");
        if ((int) mult.size() < cfg_.ple_ngram || (int) offs.size() < cfg_.ple_n_heads ||
            (int) vocs.size() < cfg_.ple_n_heads) {
            fail("PLE hash arrays are too short");
        }
        for (int i = 0; i < cfg_.ple_ngram; ++i) cfg_.ple_mult[i] = (uint64_t) mult[i];
        for (int i = 0; i < cfg_.ple_n_heads; ++i) {
            cfg_.ple_off[i] = (uint32_t) offs[i];
            cfg_.ple_vocab[i] = (uint32_t) vocs[i];
        }
    }

    const auto * tokens = gguf_.get("tokenizer.ggml.tokens");
    cfg_.n_vocab = tokens ? (int) tokens->size() : 0;

    if (cfg_.n_layer <= 0 || cfg_.n_embd <= 0 || cfg_.n_head <= 0 || cfg_.head_dim <= 0) {
        fail("incomplete qwen4exp hyperparameters");
    }
    if (cfg_.hc <= 1 || cfg_.hc_lr <= 0) fail("bad hyper-connection config");
    if (cfg_.n_head_kv <= 0 || cfg_.n_head % cfg_.n_head_kv != 0) fail("bad GQA config");
    if (cfg_.ssm_state <= 0 || cfg_.ssm_groups <= 0 || cfg_.ssm_dt_rank <= 0) fail("bad GDN config");

    // Shape checks for the tensors the executor addresses directly.
    auto check = [&](const char * name, std::initializer_list<int64_t> want) {
        const auto & t = gguf_.require(name);
        size_t i = 0;
        for (int64_t v : want) {
            if (i >= t.n_dims || (int64_t) t.ne[i] != v) {
                fail(fmt("tensor %s has shape [%" PRIu64 ", %" PRIu64 ", %" PRIu64 "], expected dim %zu = %" PRId64,
                         name, t.ne[0], t.ne[1], t.ne[2], i, v));
            }
            ++i;
        }
    };
    check("token_embd.weight", {cfg_.n_embd, cfg_.n_vocab});
    check("output.weight", {cfg_.n_embd, cfg_.n_vocab});
    check("output_hc_norm.weight", {cfg_.hc_dim});
    check("output_hc_down.weight", {cfg_.hc_dim, cfg_.hc_lr});
    check("output_hc_up.weight", {cfg_.hc_lr, cfg_.hc_dim});
    if (cfg_.ple_n_heads > 0) {
        const auto & t = gguf_.require("per_layer_token_embd.weight");
        if (t.n_dims != 2 || (int) t.ne[0] != cfg_.ple_head_dim) fail("bad PLE table shape");
    }

    weight_bytes_ = 0;
    for (const auto * t : gguf_.tensors()) weight_bytes_ += tensor_nbytes(*t);

    tok_.load(gguf_);
    if (cfg_.n_vocab != tok_.n_vocab()) fail("tokenizer vocab size mismatch");
}

void Model::close() {
    gguf_.close();
    weight_bytes_ = 0;
}

const TensorInfo & Model::info(const std::string & name) const { return gguf_.require(name); }

MatView Model::mat(const std::string & name) const {
    const auto & t = gguf_.require(name);
    if (t.n_dims != 2) fail("tensor is not 2D: " + name);
    MatView v;
    v.data = t.data;
    v.type = t.type;
    v.n_in = (int64_t) t.ne[0];
    v.n_out = (int64_t) t.ne[1];
    v.stride = (int64_t) tensor_row_bytes(t.type, t.ne[0]);
    return v;
}

MatView Model::expert(const std::string & name, int e) const {
    const auto & t = gguf_.require(name);
    if (t.n_dims != 3) fail("expert tensor is not 3D: " + name);
    if (e < 0 || e >= (int) t.ne[2]) fail("expert index out of range");
    MatView v;
    v.data = t.data + (size_t) e * tensor_row_bytes(t.type, t.ne[0]) * t.ne[1];
    v.type = t.type;
    v.n_in = (int64_t) t.ne[0];
    v.n_out = (int64_t) t.ne[1];
    v.stride = (int64_t) tensor_row_bytes(t.type, t.ne[0]);
    return v;
}

const float * Model::f32(const std::string & name) const {
    const auto & t = gguf_.require(name);
    if (t.type != 0) fail("tensor is not F32: " + name);
    return (const float *) t.data;
}

const uint8_t * Model::raw(const std::string & name) const { return gguf_.require(name).data; }

std::string Model::describe() const {
    int n_recr = 0, n_attn = 0;
    for (int i = 0; i < cfg_.n_layer; ++i) (cfg_.recr(i) ? n_recr : n_attn)++;
    return fmt("%s: %d layers (%d GDN, %d QSA), hidden %d, vocab %d, %d experts top-%d, HC%d, PLE@%d, %.2f GiB",
               cfg_.name.c_str(), cfg_.n_layer, n_recr, n_attn, cfg_.n_embd, cfg_.n_vocab,
               cfg_.n_expert, cfg_.n_expert_used, cfg_.hc, cfg_.ple_layer,
               (double) weight_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

} // namespace qwen4
