#include "qwen4/chat.h"
#include "qwen4/engine.h"
#include "qwen4/model.h"
#include "qwen4/server.h"

#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace qwen4;

namespace {
Server * g_server = nullptr;
void on_sigint(int) {
    if (g_server) g_server->stop();
}
std::string expand_home(std::string p) {
    if (!p.empty() && p[0] == '~') {
        const char * h = std::getenv("HOME");
        if (h) p = std::string(h) + p.substr(1);
    }
    return p;
}
void usage() {
    std::fprintf(stderr,
        "qwen4-server - native Qwen4-35B-A3B (qwen4exp) runtime\n"
        "usage: qwen4-server [options]\n"
        "  --model PATH       model dir or first shard (default: QWEN4_MODEL or ~/.omlx/.../UD-Q4_K_XL)\n"
        "  --host ADDR        bind address (default 127.0.0.1)\n"
        "  --port N           port (default 8080)\n"
        "  --ctx N            context limit per sequence (default 16384)\n"
        "  --threads N        CPU worker threads (default cores-1, capped 16)\n"
        "  --chunk N          prefill chunk size (default 64)\n"
        "  --max-seqs N       state slots advertised (default 2)\n"
        "  --metal-lib PATH   custom kernel dylib (also enables the plug-in)\n"
        "  --metal            enable auto-detected Metal kernel plug-in\n"
        "  --no-metal         disable the kernel plug-in (default)\n"
        "  --inspect          print model/state information and exit\n"
        "  --smoke TEXT       run one chat completion through the native executor and exit\n"
        "  --max-tokens N     smoke generation limit (default 32)\n"
        "  --temperature F    smoke temperature (default 0)\n"
        "  --verbose          print load/plug-in details\n");
}
} // namespace

int main(int argc, char ** argv) {
    std::string model_path = getenv_str("QWEN4_MODEL",
        expand_home("~/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL"));
    std::string host = "127.0.0.1";
    int port = 8080;
    int ctx = 16384;
    int threads = 0;
    int chunk = 64;
    int max_seqs = 2;
    int smoke_max = 32;
    float smoke_temp = 0.0f;
    bool inspect = false;
    bool no_metal = false;
    bool want_metal = false;
    bool verbose = false;
    std::string smoke_text;
    std::string metal_lib;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_path = expand_home(argv[++i]);
        else if (!std::strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!std::strcmp(argv[i], "--port") && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-seqs") && i + 1 < argc) max_seqs = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--metal-lib") && i + 1 < argc) metal_lib = argv[++i];
        else if (!std::strcmp(argv[i], "--no-metal")) no_metal = true;
        else if (!std::strcmp(argv[i], "--metal")) want_metal = true;
        else if (!std::strcmp(argv[i], "--inspect")) inspect = true;
        else if (!std::strcmp(argv[i], "--smoke") && i + 1 < argc) smoke_text = argv[++i];
        else if (!std::strcmp(argv[i], "--max-tokens") && i + 1 < argc) smoke_max = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--temperature") && i + 1 < argc) smoke_temp = (float) std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--verbose")) verbose = true;
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) { usage(); return 0; }
        else { std::fprintf(stderr, "unknown option: %s\n", argv[i]); usage(); return 2; }
    }

    try {
        Model model;
        Stopwatch sw;
        model.load(model_path);
        const auto & c = model.config();
        std::printf("%s\n", model.describe().c_str());
        std::printf("loaded in %.2f s (mmap)\n", sw.seconds());
        if (verbose) {
            std::printf("ctx limit %d, prefill chunk %d, max seqs %d\n", ctx, chunk, max_seqs);
        }

        EngineOptions eo;
        eo.n_threads = threads;
        eo.ctx = ctx;
        eo.max_seqs = max_seqs;
        eo.prefill_chunk = chunk;
        eo.use_metal_plugin = !no_metal && (want_metal || !metal_lib.empty());
        eo.metal_lib = metal_lib;
        eo.verbose = verbose;
        Engine engine;
        engine.init(&model, eo);
        std::printf("backend: %s, threads: %d\n", engine.backend_name().c_str(), engine.n_threads());

        if (inspect) {
            const int64_t conv_ch = 2LL * c.ssm_state * c.ssm_groups + 1LL * c.ssm_state * c.ssm_dt_rank;
            int n_recr = 0, n_attn = 0;
            for (int il = 0; il < c.n_layer; ++il) (c.recr(il) ? n_recr : n_attn)++;
            const int64_t gdn = (int64_t) n_recr * c.ssm_dt_rank * c.ssm_state * c.ssm_state * 4;
            const int64_t kv = (int64_t) n_attn * ctx * c.n_head_kv * c.head_dim * 2 * 4;
            const int64_t idx = (int64_t) n_attn * ctx * c.idx_dim * 4;
            std::printf("state/seq @ctx=%d: GDN %.1f MiB, conv %.1f MiB, KV %.1f MiB, idx %.1f MiB, total %.1f MiB\n",
                        ctx, gdn / 1048576.0, (double) n_recr * (c.ssm_conv - 1) * conv_ch * 4 / 1048576.0,
                        kv / 1048576.0, idx / 1048576.0,
                        (gdn + kv + idx) / 1048576.0 + 4.0);
            std::printf("weight bytes: %.2f GiB\n", model.weight_bytes() / 1073741824.0);
            return 0;
        }

        if (!smoke_text.empty()) {
            ChatMessage m;
            m.role = "user";
            m.content = Json(smoke_text);
            ChatOptions co;
            co.enable_thinking = false;
            co.reasoning_effort = "off";
            const std::string prompt = render_chat({m}, co);
            const auto ids = model.tokenizer().encode(prompt, true);
            std::printf("prompt tokens: %zu\n", ids.size());
            SeqState st = engine.make_state(0);
            SamplingParams sp;
            sp.temperature = smoke_temp;
            sp.max_tokens = smoke_max;
            sp.top_k = 20;
            sp.top_p = 0.95f;
            Stopwatch gen;
            auto cb = [&](const TokenEvent & ev) {
                if (!ev.final) { std::fputs(ev.text.c_str(), stdout); std::fflush(stdout); }
            };
            GenerateResult gr = generate(engine, st, ids, sp, model.tokenizer(), cb, nullptr);
            std::printf("\nfinish=%s prompt=%d completion=%zu prefill=%.1fms decode=%.1fms total=%.1fs\n",
                        gr.finish_reason.c_str(), gr.prompt_tokens, gr.tokens.size(),
                        gr.prefill_ms, gr.decode_ms, gen.seconds());
            engine.free_state(st);
            return 0;
        }

        Server server;
        g_server = &server;
        std::signal(SIGINT, on_sigint);
        std::signal(SIGTERM, on_sigint);
        ServerOptions so;
        so.host = host;
        so.port = port;
        so.default_max_tokens = 512;
        so.verbose = verbose;
        server.run(engine, model, so);
        g_server = nullptr;
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
