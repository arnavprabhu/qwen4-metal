// Reference logits dumper. Uses the installed libllama ONLY as a numerical
// oracle for validating the native executor. The model must be the patched
// `qwen2` pre-tokenizer clone because stock llama.cpp b12774 does not know the
// `qwen4` pre-tokenizer string.
#include <llama.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

static void usage() {
    std::fprintf(stderr, "usage: ref-logits -m MODEL --ids 1,2,3 [--steps N] [--top N]\n");
}

int main(int argc, char ** argv) {
    std::string model;
    std::vector<int32_t> ids;
    int steps = 1, top = 10;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!std::strcmp(argv[i], "--ids") && i + 1 < argc) {
            std::string s = argv[++i];
            char * p = s.data();
            while (*p) {
                char * e = nullptr;
                long v = std::strtol(p, &e, 10);
                if (e == p) break;
                ids.push_back((int32_t) v);
                p = e;
                while (*p == ',' || *p == ' ') ++p;
            }
        } else if (!std::strcmp(argv[i], "--steps") && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--top") && i + 1 < argc) top = std::atoi(argv[++i]);
        else { usage(); return 2; }
    }
    if (model.empty() || ids.empty()) { usage(); return 2; }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) { std::fprintf(stderr, "load failed\n"); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) { std::fprintf(stderr, "ctx failed\n"); return 1; }

    std::vector<int32_t> seq = ids;
    int32_t pos = 0;
    for (int step = 0; step < steps; ++step) {
        llama_batch b = llama_batch_init(512, 0, 1);
        const size_t start = (step == 0) ? 0 : seq.size() - 1;
        for (size_t i = start; i < seq.size(); ++i) {
            b.token[b.n_tokens] = seq[i];
            b.pos[b.n_tokens] = pos++;
            b.n_seq_id[b.n_tokens] = 1;
            b.seq_id[b.n_tokens][0] = 0;
            b.logits[b.n_tokens] = (i + 1 == seq.size());
            b.n_tokens++;
        }
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
        const float * logits = llama_get_logits_ith(ctx, b.n_tokens - 1);
        const int n = llama_vocab_n_tokens(llama_model_get_vocab(m));
        std::vector<int32_t> idx((size_t) n);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top, idx.end(),
                          [&](int32_t a, int32_t c) { return logits[a] > logits[c]; });
        std::printf("step %d:", step);
        for (int i = 0; i < top; ++i) std::printf(" %d:%.4f", idx[(size_t) i], logits[idx[(size_t) i]]);
        std::printf("\n");
        const int32_t next = idx[0];
        llama_batch_free(b);
        if (step + 1 < steps) seq.push_back(next);
    }
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
