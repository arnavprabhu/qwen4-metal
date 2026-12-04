// qwen4-inspect: open the GGUF split, validate qwen4exp metadata/tensors,
// exercise the tokenizer, and print memory/state estimates without loading
// weights into anonymous memory (mmap only).
#include "qwen4/gguf.h"
#include "qwen4/tokenizer.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace qwen4;

static int usage() {
    std::fprintf(stderr,
        "usage: qwen4-inspect --model PATH [--text TEXT] [--json]\n"
        "  PATH may be a model directory, the first shard, or any shard.\n");
    return 2;
}

static const GgufValue * md_get(const GgufModel & m, const char * key) { return m.get(key); }

static int64_t md_i64(const GgufModel & m, const char * key, int64_t fallback = 0) {
    const auto * v = m.get(key);
    return v ? v->as_i64() : fallback;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string text = "Hello, Qwen4! 123 <|im_start|>user\nhi<|im_end|>\n";
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(argv[i], "--text") && i + 1 < argc) text = argv[++i];
        else if (!std::strcmp(argv[i], "--json")) json = true;
        else return usage();
    }
    if (model_path.empty()) return usage();

    try {
        Stopwatch sw;
        const auto paths = resolve_model_shards(model_path);
        GgufModel model;
        model.open(paths);
        const double load_s = sw.seconds();

        const auto * arch = md_get(model, "general.architecture");
        const std::string architecture = arch ? arch->as_str() : "(missing)";
        if (architecture != "qwen4exp") {
            std::fprintf(stderr, "ERROR: architecture is '%s', expected 'qwen4exp'\n", architecture.c_str());
            return 3;
        }

        std::map<std::string, uint64_t> bytes_by_type;
        uint64_t total_bytes = 0;
        for (const auto * t : model.tensors()) {
            const uint64_t nb = tensor_nbytes(*t);
            bytes_by_type[ggml_type_name(t->type)] += nb;
            total_bytes += nb;
        }

        std::printf("model: %s\n", model_path.c_str());
        std::printf("shards: %zu, tensors: %zu, mapped: %.3f GiB, parsed in %.3f s\n",
                    paths.size(), model.n_tensors(), (double) total_bytes / (1024.0 * 1024.0 * 1024.0), load_s);
        std::printf("architecture: %s\n", architecture.c_str());
        std::printf("name: %s\n", md_get(model, "general.name") ? md_get(model, "general.name")->as_str().c_str() : "?");
        std::printf("layers(all): %" PRId64 ", hidden: %" PRId64 ", vocab: %" PRId64 "\n",
                    md_i64(model, "qwen4exp.block_count"), md_i64(model, "qwen4exp.embedding_length"),
                    md_get(model, "tokenizer.ggml.tokens") ? (int64_t) md_get(model, "tokenizer.ggml.tokens")->size() : -1);
        std::printf("experts: %" PRId64 " top-%" PRId64 ", ff_exp: %" PRId64 ", shared: %" PRId64 "\n",
                    md_i64(model, "qwen4exp.expert_count"), md_i64(model, "qwen4exp.expert_used_count"),
                    md_i64(model, "qwen4exp.expert_feed_forward_length"),
                    md_i64(model, "qwen4exp.expert_shared_feed_forward_length"));
        std::printf("attention: heads %" PRId64 ", kv %" PRId64 ", head_dim %" PRId64 ", rope %" PRId64 "\n",
                    md_i64(model, "qwen4exp.attention.head_count"), md_i64(model, "qwen4exp.attention.head_count_kv"),
                    md_i64(model, "qwen4exp.attention.key_length"), md_i64(model, "qwen4exp.rope.dimension_count"));
        const auto * cr = md_get(model, "qwen4exp.attention.compress_ratios");
        int64_t kpool = 0;
        if (cr) {
            for (const auto & v : cr->arr) {
                if (v.as_i64() > 0) { kpool = v.as_i64(); break; }
            }
        }
        std::printf("QSA: indexer heads %" PRId64 ", dim %" PRId64 ", top_k %" PRId64 ", kpool %" PRId64 "\n",
                    md_i64(model, "qwen4exp.attention.indexer.head_count"),
                    md_i64(model, "qwen4exp.attention.indexer.key_length"),
                    md_i64(model, "qwen4exp.attention.indexer.top_k"), kpool);
        std::printf("GDN: conv %" PRId64 ", state %" PRId64 ", groups %" PRId64 ", dt-rank %" PRId64 ", inner %" PRId64 "\n",
                    md_i64(model, "qwen4exp.ssm.conv_kernel"), md_i64(model, "qwen4exp.ssm.state_size"),
                    md_i64(model, "qwen4exp.ssm.group_count"), md_i64(model, "qwen4exp.ssm.time_step_rank"),
                    md_i64(model, "qwen4exp.ssm.inner_size"));
        std::printf("HC: %" PRId64 " streams, low-rank %" PRId64 "\n",
                    md_i64(model, "qwen4exp.hyper_connection.count"), md_i64(model, "qwen4exp.hyper_connection.low_rank"));
        const auto * ple_layers = md_get(model, "qwen4exp.ple.layers");
        std::printf("PLE: layers=%s ngram=%" PRId64 " heads/ngram=%" PRId64 " head_dim=%" PRId64 " table_rows=%" PRId64 "\n",
                    ple_layers && ple_layers->size() ? std::to_string(ple_layers->arr[0].as_i64()).c_str() : "none",
                    md_i64(model, "qwen4exp.ple.ngram_size"), md_i64(model, "qwen4exp.ple.heads_per_ngram"),
                    md_i64(model, "qwen4exp.embedding_length_per_layer_input"),
                    model.find("per_layer_token_embd.weight") ? (int64_t) model.find("per_layer_token_embd.weight")->ne[1] : 0);

        std::printf("bytes by type:\n");
        for (const auto & kv : bytes_by_type) {
            std::printf("  %-8s %8.3f GiB\n", kv.first.c_str(), (double) kv.second / (1024.0 * 1024.0 * 1024.0));
        }

        // Required tensors for the trunk.
        std::vector<std::string> required = {
            "token_embd.weight", "output.weight",
            "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
            "per_layer_token_embd.weight",
        };
        for (int il = 0; il < 40; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            for (const char * suffix : {".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight",
                                        ".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight",
                                        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
                                        ".hc_attn_norm.weight", ".hc_attn_down_inject.weight", ".hc_attn_up.weight",
                                        ".hc_ffn_norm.weight", ".hc_ffn_down_inject.weight", ".hc_ffn_up.weight"}) {
                required.push_back(p + (suffix + 1));
            }
        }
        int missing = 0;
        for (const auto & name : required) {
            if (!model.find(name)) {
                std::fprintf(stderr, "missing required tensor: %s\n", name.c_str());
                ++missing;
            }
        }
        std::printf("required tensors: %s (%d missing)\n", missing ? "FAIL" : "ok", missing);

        // Memory estimates for one 32k sequence.
        const int64_t n_layer = md_i64(model, "qwen4exp.block_count") - 1;
        int64_t n_recr = 0;
        if (const auto * rl = md_get(model, "qwen4exp.attention.recurrent_layers")) {
            for (size_t i = 0; i < rl->size() && (int) i < n_layer; ++i) n_recr += rl->arr[i].as_bool();
        }
        const int64_t n_attn = n_layer - n_recr;
        const int64_t hc = md_i64(model, "qwen4exp.hyper_connection.count");
        const int64_t hc_dim = hc * md_i64(model, "qwen4exp.embedding_length");
        const int64_t d_state = md_i64(model, "qwen4exp.ssm.state_size");
        const int64_t n_v_heads = md_i64(model, "qwen4exp.ssm.time_step_rank");
        const int64_t conv_ch = 2 * d_state * md_i64(model, "qwen4exp.ssm.group_count") + d_state * n_v_heads;
        const int64_t gdn_state_bytes = n_recr * n_v_heads * d_state * d_state * 4;
        const int64_t gdn_conv_bytes = n_recr * (md_i64(model, "qwen4exp.ssm.conv_kernel") - 1) * conv_ch * 4;
        const int64_t ple_conv_bytes = (md_i64(model, "qwen4exp.ple.conv_kernel") - 1) * md_i64(model, "qwen4exp.ple.ngram_size") * hc_dim * 4;
        const int64_t kv_per_tok = n_attn * 2 * md_i64(model, "qwen4exp.attention.head_count_kv") *
                                   md_i64(model, "qwen4exp.attention.key_length") * 4;
        const int64_t idx_per_tok = n_attn * md_i64(model, "qwen4exp.attention.indexer.key_length") * 4;
        std::printf("state/seq: GDN %.1f MiB + conv %.1f MiB + PLE %.1f MiB; KV %.1f KiB/token + idx %.2f KiB/token\n",
                    (double) gdn_state_bytes / (1024.0 * 1024.0), (double) gdn_conv_bytes / (1024.0 * 1024.0),
                    (double) ple_conv_bytes / (1024.0 * 1024.0), (double) kv_per_tok / 1024.0,
                    (double) idx_per_tok / 1024.0);
        std::printf("32k KV+idx per seq: %.2f GiB; 1M: %.2f GiB\n",
                    (double) (kv_per_tok + idx_per_tok) * 32768 / (1024.0 * 1024.0 * 1024.0),
                    (double) (kv_per_tok + idx_per_tok) * 1048576 / (1024.0 * 1024.0 * 1024.0));

        Stopwatch ts;
        Tokenizer tok;
        tok.load(model);
        const double tok_s = ts.seconds();
        std::printf("%s (loaded in %.3f s)\n", tok.describe().c_str(), tok_s);
        std::printf("special tokens (first 24):");
        for (size_t i = 0; i < tok.n_special() && i < 24; ++i) {
            // We only have the count in the public API; print known markers.
            (void) i;
        }
        for (const char * s : {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>",
                               "<tool_call>", "</tool_call>", "<|vision_start|>"}) {
            const int32_t id = tok.id_of(s);
            if (id >= 0) std::printf(" [%s]=%d", s, id);
        }
        std::printf("\n");

        const auto ids = tok.encode(text, true);
        std::printf("encode(%zu bytes) -> %zu ids:", text.size(), ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i < 200) std::printf(" %d", ids[i]);
        }
        std::printf("%s\n", ids.size() > 200 ? " ..." : "");
        if (std::getenv("QWEN4_PIECES")) {
            for (size_t i = 0; i < ids.size(); ++i) {
                std::printf("  [%zu] %d = '%s'\n", i, ids[i], tok.piece(ids[i]).c_str());
            }
        }
        const std::string round = tok.decode(ids, false);
        std::printf("decode roundtrip: %s\n", round == text ? "exact" : "MISMATCH");
        if (round != text) {
            std::printf("  in : [%s]\n  out: [%s]\n", text.c_str(), round.c_str());
        }

        if (json) {
            std::printf("{\"architecture\":\"%s\",\"tensors\":%zu,\"model_gib\":%.3f,\"tokenizer_vocab\":%d}\n",
                        architecture.c_str(), model.n_tensors(), (double) total_bytes / (1024.0 * 1024.0 * 1024.0),
                        tok.n_vocab());
        }
        return missing ? 4 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
