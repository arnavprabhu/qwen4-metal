#include "qwen4/ggml_cpu_plugin.h"
#include "qwen4/model.h"
#include "qwen4/quant.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace qwen4;

static double bench(Model & m, const char * name, int e, int T, int iters, bool fast) {
    const auto & t = m.info(name);
    const MatView w = e >= 0 ? m.expert(name, e) : m.mat(name);
    std::vector<float> x((size_t) T * w.n_in), y((size_t) T * w.n_out);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-1, 1);
    for (auto & v : x) v = d(rng);
    ThreadPool pool(8);
    // warm
    quant::matmul(w.type, w.data, w.n_in, w.n_out, x.data(), y.data(), T, pool);
    Stopwatch sw;
    for (int i = 0; i < iters; ++i) {
        quant::matmul(w.type, w.data, w.n_in, w.n_out, x.data(), y.data(), T, pool);
    }
    const double s = sw.seconds() / iters;
    // checksum
    double sum = 0;
    for (float v : y) sum += v;
    std::printf("  %-28s e=%d T=%d %8.3f ms  %7.1f GFLOP/s  chk=%.3f\n",
                name, e, T, s * 1000.0, (2.0 * T * w.n_in * w.n_out / 1e9) / s, sum);
    return s;
}

int main(int argc, char ** argv) {
    std::string path = argc > 1 ? argv[1] : getenv_str("QWEN4_MODEL", "");
    Model m;
    m.load(path);
    std::printf("fast path: %d\n", (int) ggml_cpu_available());
    std::string err;
    if (ggml_cpu_load(err)) {
        std::printf("loaded %s\n", ggml_cpu_name().c_str());
        quant::set_cpu_fast_matmul(ggml_cpu_matmul);
    } else {
        std::printf("load failed: %s\n", err.c_str());
    }
    for (int T : {1, 8, 64}) {
        bench(m, "blk.0.ffn_gate_exps.weight", 0, T, 10, true);
        bench(m, "blk.0.ffn_up_exps.weight", 0, T, 10, true);
        bench(m, "blk.0.ffn_down_exps.weight", 0, T, 10, true);
        bench(m, "blk.1.ple_key.weight", -1, T, 10, true);
        bench(m, "blk.1.ple_value.weight", -1, T, 10, true);
        bench(m, "blk.0.attn_qkv_gate.weight", -1, T, 10, true);
        bench(m, "blk.3.attn_q.weight", -1, T, 10, true);
        bench(m, "output.weight", -1, T, 3, true);
    }
    quant::set_cpu_fast_matmul(nullptr);
    std::printf("reference CPU:\n");
    for (int T : {1, 8}) {
        bench(m, "blk.0.ffn_gate_exps.weight", 0, T, 3, false);
        bench(m, "blk.0.attn_qkv_gate.weight", -1, T, 3, false);
        bench(m, "output.weight", -1, T, 1, false);
    }
    return 0;
}
