// qwen4-forward-test: load the split GGUF, run a prompt through the native
// executor, and print the next-token distribution. This is the numerical
// smoke test; it intentionally does not start the HTTP server.
#include "qwen4/engine.h"
#include "qwen4/model.h"
#include "qwen4/sampler.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace qwen4;

int main(int argc, char ** argv) {
    std::string path, prompt = "Hello";
    int ctx = 2048, max_tokens = 8, threads = 0, chunk = 16;
    float temp = 0.0f;
    uint64_t seed = 1234;
    bool no_metal = false;
    bool want_metal = false;
    std::string metal_lib;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) path = argv[++i];
        else if (!std::strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float) std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint64_t) std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--no-metal")) no_metal = true;
        else if (!std::strcmp(argv[i], "--metal")) want_metal = true;
        else if (!std::strcmp(argv[i], "--metal-lib") && i + 1 < argc) metal_lib = argv[++i];
        else { std::fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (path.empty()) { std::fprintf(stderr, "usage: qwen4-forward-test --model PATH [--prompt TEXT]\n"); return 2; }
    try {
        Model model;
        Stopwatch sw;
        model.load(path);
        std::printf("loaded in %.2f s: %s\n", sw.seconds(), model.describe().c_str());

        EngineOptions opt;
        opt.ctx = ctx;
        opt.n_threads = threads;
        opt.prefill_chunk = chunk;
        opt.verbose = true;
        opt.use_metal_plugin = !no_metal && (want_metal || !metal_lib.empty());
        opt.metal_lib = metal_lib;
        Engine engine;
        engine.init(&model, opt);
        std::printf("engine: %s, %d threads, ctx %d, chunk %d\n",
                    engine.backend_name().c_str(), engine.n_threads(), opt.ctx, opt.prefill_chunk);

        SeqState st = engine.make_state(0);
        std::printf("state: %.1f MiB/seq (GDN+conv+cache)\n", (double) st.bytes() / (1024.0 * 1024.0));

        const auto ids = model.tokenizer().encode(prompt, true);
        std::printf("prompt: %zu tokens:", ids.size());
        for (size_t i = 0; i < ids.size() && i < 24; ++i) std::printf(" %d", ids[i]);
        std::printf("%s\n", ids.size() > 24 ? " ..." : "");

        Stopwatch pf;
        engine.prefill(st, ids, engine.logits_buffer());
        const double pms = pf.seconds() * 1000.0;
        std::printf("prefill: %.1f ms (%.2f tok/s, pos=%d)\n", pms,
                    pms > 0 ? ids.size() * 1000.0 / pms : 0.0, st.pos);

        SamplingParams sp;
        sp.temperature = temp;
        sp.top_k = 20;
        sp.top_p = 0.95f;
        sp.seed = seed;
        sp.max_tokens = max_tokens;
        std::mt19937_64 rng(seed);
        std::vector<int32_t> recent;
        std::vector<float> logits(engine.logits_buffer(), engine.logits_buffer() + engine.n_vocab());

        std::printf("top-10 next tokens:\n");
        std::vector<int32_t> idx((size_t) logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[(size_t) a] > logits[(size_t) b]; });
        for (int i = 0; i < 10; ++i) {
            const int32_t id = idx[(size_t) i];
            std::printf("  %2d. id %6d  logit %8.3f  %s\n", i + 1, id, logits[(size_t) id],
                        model.tokenizer().piece(id).c_str());
        }

        std::printf("greedy sample: ");
        for (int step = 0; step < max_tokens; ++step) {
            {
                std::vector<int32_t> top((size_t) logits.size());
                std::iota(top.begin(), top.end(), 0);
                std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                                  [&](int32_t a, int32_t b) { return logits[(size_t) a] > logits[(size_t) b]; });
                std::printf("\n  step %d top5:", step);
                for (int i = 0; i < 5; ++i) std::printf(" %d:%.4f", top[(size_t) i], logits[(size_t) top[(size_t) i]]);
                std::printf(" | ");
            }
            const int32_t tok = sample_token(logits, sp, recent, rng);
            std::printf("%d ", tok);
            std::fflush(stdout);
            if (tok == model.tokenizer().eos_id()) break;
            recent.push_back(tok);
            Stopwatch ds;
            engine.decode_one(st, tok, logits.data());
            if (step == 0) std::printf("(first decode %.1f ms) ", ds.seconds() * 1000.0);
        }
        std::printf("\ntext: [%s]\n", model.tokenizer().decode(recent, false).c_str());
        std::printf("state after: pos=%d, %.1f MiB\n", st.pos, (double) st.bytes() / (1024.0 * 1024.0));
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
