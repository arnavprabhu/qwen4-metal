#include "qwen4/ggml_cpu_plugin.h"
#include "qwen4/common.h"

#include <atomic>
#include <dlfcn.h>
#include <cstring>

namespace qwen4 {

namespace {

using quantize_q8_K_fn = void (*)(const float *, void *, int64_t);
using quantize_q8_0_fn = void (*)(const float *, void *, int64_t);
using vec_dot_fn = void (*)(int, float *, size_t, const void *, size_t, const void *, size_t, int);

void * g_dl = nullptr;
quantize_q8_K_fn g_q8_K = nullptr;
quantize_q8_0_fn g_q8_0 = nullptr;
vec_dot_fn g_dot_q4 = nullptr;
vec_dot_fn g_dot_q5 = nullptr;
vec_dot_fn g_dot_q6 = nullptr;
vec_dot_fn g_dot_q8 = nullptr;
std::string g_name;

constexpr size_t kQ8KBlockBytes = 292; // float d + 256 int8 + 32 int16
constexpr size_t kQ8_0BlockBytes = 34; // half d + 32 int8

bool load_one(const std::string & path, std::string & err) {
    void * dl = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl) { err = dlerror(); return false; }
    auto q8 = (quantize_q8_K_fn) ::dlsym(dl, "quantize_row_q8_K");
    auto q80 = (quantize_q8_0_fn) ::dlsym(dl, "quantize_row_q8_0");
    auto d4 = (vec_dot_fn) ::dlsym(dl, "ggml_vec_dot_q4_K_q8_K");
    auto d5 = (vec_dot_fn) ::dlsym(dl, "ggml_vec_dot_q5_K_q8_K");
    auto d6 = (vec_dot_fn) ::dlsym(dl, "ggml_vec_dot_q6_K_q8_K");
    auto d8 = (vec_dot_fn) ::dlsym(dl, "ggml_vec_dot_q8_0_q8_0");
    if (!q8 || !q80 || !d4 || !d5 || !d6 || !d8) {
        err = "missing q8_K/q8_0/dot symbols in " + path;
        ::dlclose(dl);
        return false;
    }
    g_dl = dl;
    g_q8_K = q8;
    g_q8_0 = q80;
    g_dot_q4 = d4;
    g_dot_q5 = d5;
    g_dot_q6 = d6;
    g_dot_q8 = d8;
    g_name = basename_of(path);
    return true;
}

} // namespace

bool ggml_cpu_load(std::string & err) {
    if (g_dl) return true;
    if (const char * env = std::getenv("QWEN4_GGML_CPU_PLUGIN")) {
        if (load_one(env, err)) return true;
    }
    const char * candidates[] = {
        "/opt/homebrew/Cellar/ggml/1.1.1/libexec/libggml-cpu-apple_m4.so",
        "/opt/homebrew/Cellar/ggml/1.1.1/libexec/libggml-cpu-apple_m2_m3.so",
        "/opt/homebrew/Cellar/ggml/1.1.1/libexec/libggml-cpu-apple_m1.so",
        "/opt/homebrew/libexec/libggml-cpu-apple_m4.so",
        "/opt/homebrew/libexec/libggml-cpu-apple_m2_m3.so",
    };
    for (const char * c : candidates) {
        if (!file_exists(c)) continue;
        std::string e;
        if (load_one(c, e)) return true;
    }
    if (err.empty()) err = "no compatible ggml CPU backend found";
    return false;
}

void ggml_cpu_unload() {
    g_q8_K = nullptr;
    g_q8_0 = nullptr;
    g_dot_q4 = g_dot_q5 = g_dot_q6 = g_dot_q8 = nullptr;
    g_name.clear();
    if (g_dl) { ::dlclose(g_dl); g_dl = nullptr; }
}

bool ggml_cpu_available() { return g_dl != nullptr; }

std::string ggml_cpu_name() { return g_name; }

bool ggml_cpu_matmul(uint32_t type, const uint8_t * w, int64_t n_in, int64_t n_out,
                     const float * x, float * y, int64_t n_tokens) {
    if (!g_dl || n_tokens <= 0) return false;
    vec_dot_fn dot = nullptr;
    quantize_q8_K_fn qf = nullptr;
    int64_t block = 0;
    size_t q8_block_bytes = 0;
    if (type == 12) { dot = g_dot_q4; qf = g_q8_K; block = 256; q8_block_bytes = kQ8KBlockBytes; }
    else if (type == 13) { dot = g_dot_q5; qf = g_q8_K; block = 256; q8_block_bytes = kQ8KBlockBytes; }
    else if (type == 14) { dot = g_dot_q6; qf = g_q8_K; block = 256; q8_block_bytes = kQ8KBlockBytes; }
    else if (type == 8) { dot = g_dot_q8; qf = g_q8_0; block = 32; q8_block_bytes = kQ8_0BlockBytes; }
    else return false;
    if ((n_in % block) != 0) return false;

    const int64_t nblocks = n_in / block;
    const size_t row_bytes = (size_t) nblocks * (type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 34);
    const size_t q8_row = (size_t) nblocks * q8_block_bytes;
    std::vector<uint8_t> q8((size_t) n_tokens * q8_row);
    for (int64_t t = 0; t < n_tokens; ++t) {
        qf(x + (size_t) t * n_in, q8.data() + (size_t) t * q8_row, n_in);
    }

    auto worker = [&](int64_t o) {
        const uint8_t * row = w + (size_t) o * row_bytes;
        for (int64_t t = 0; t < n_tokens; ++t) {
            float sum = 0.0f;
            dot((int) n_in, &sum, 0, row, 0, q8.data() + (size_t) t * q8_row, 0, 1);
            y[(size_t) t * n_out + (size_t) o] = sum;
        }
    };
    // A persistent pool is important: this hook is called hundreds of times
    // per decoded token. The engine's own pool is not visible here because the
    // hook signature is engine-agnostic.
    static ThreadPool pool(8);
    if (n_out < 32) {
        for (int64_t o = 0; o < n_out; ++o) worker(o);
        return true;
    }
    pool.parallel_for(n_out, worker);
    return true;
}

} // namespace qwen4
