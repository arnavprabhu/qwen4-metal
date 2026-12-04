#include "qwen4/metal_plugin.h"
#include "qwen4/kernel_api.h"

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {

namespace {
void * g_dl = nullptr;
const qwen4_kernel_api * g_api = nullptr;
qwen4_kernel_ctx * g_ctx = nullptr;
qwen4_moe_decode_fn g_moe_decode = nullptr;
std::string g_name;
} // namespace

bool metal_plugin_load(const std::string & path, std::string & err) {
    if (g_api) return true;
    g_dl = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g_dl) {
        err = fmt("dlopen %s: %s", path.c_str(), dlerror());
        return false;
    }
    auto get = (qwen4_get_kernel_api_fn) ::dlsym(g_dl, "qwen4_get_kernel_api");
    if (!get) {
        err = "missing qwen4_get_kernel_api symbol in " + path;
        ::dlclose(g_dl);
        g_dl = nullptr;
        return false;
    }
    const qwen4_kernel_api * api = get();
    if (!api || api->abi_version != QWEN4_KERNEL_ABI_VERSION) {
        err = fmt("kernel ABI mismatch: got %u, need %u",
                  api ? api->abi_version : 0u, (unsigned) QWEN4_KERNEL_ABI_VERSION);
        ::dlclose(g_dl);
        g_dl = nullptr;
        return false;
    }
    if (!api->init || !api->matmul_q) {
        err = "kernel plug-in lacks init or matmul_q";
        ::dlclose(g_dl);
        g_dl = nullptr;
        return false;
    }
    char buf[512] = {0};
    if (api->init(nullptr, &g_ctx, buf, sizeof(buf)) != 0) {
        err = std::string("kernel init failed: ") + buf;
        ::dlclose(g_dl);
        g_dl = nullptr;
        return false;
    }
    g_api = api;
    if (std::getenv("QWEN4_METAL_ROUTED_MOE")) {
        g_moe_decode = reinterpret_cast<qwen4_moe_decode_fn>(::dlsym(g_dl, "qwen4_moe_decode"));
    }
    g_name = api->name ? api->name : "metal";
    return true;
}

void metal_plugin_unload() {
    if (g_api && g_ctx && g_api->destroy) g_api->destroy(g_ctx);
    g_ctx = nullptr;
    g_api = nullptr;
    g_moe_decode = nullptr;
    g_name.clear();
    if (g_dl) { ::dlclose(g_dl); g_dl = nullptr; }
}

bool metal_plugin_available() { return g_api != nullptr; }

std::string metal_plugin_name() { return g_name; }

bool metal_plugin_matmul(uint32_t type, const uint8_t * w, int64_t n_in, int64_t n_out,
                         const float * x, float * y, int64_t n_tokens) {
    if (!g_api || !g_api->matmul_q) return false;
    return g_api->matmul_q(g_ctx, type, w, n_in, n_out, x, y, n_tokens) == 0;
}

bool metal_plugin_moe_decode_available() { return g_moe_decode != nullptr; }

bool metal_plugin_moe_decode(const qwen4_moe_tensor tensors[3], const uint32_t ids[8],
                             const float weights[8], const float * input, float * output) {
    return g_moe_decode && g_moe_decode(g_ctx, tensors, ids, weights, input, output) == 0;
}

} // namespace qwen4
