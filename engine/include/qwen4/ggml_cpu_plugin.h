#pragma once

#include "qwen4/quant.h"
#include "qwen4/kernel_api.h"

#include <string>

namespace qwen4 {

// Optional fast CPU path using ggml's NEON/AVX quantized dot kernels from the
// Homebrew ggml CPU backend plug-in. This is a low-level kernel dependency, not
// a graph runtime: the engine still owns addressing, state and scheduling.
bool ggml_cpu_load(std::string & err);
void ggml_cpu_unload();
bool ggml_cpu_available();
std::string ggml_cpu_name();

bool ggml_cpu_matmul(uint32_t type, const uint8_t * w, int64_t n_in, int64_t n_out,
                     const float * x, float * y, int64_t n_tokens);
bool ggml_cpu_moe_decode(const qwen4_moe_tensor tensors[3], const uint32_t ids[8],
                         const float weights[8], const float * input, float * output,
                         ThreadPool & pool);
void ggml_cpu_hc_up(const uint8_t * weights, const float * low_rank, const float * normalized,
                   float * mixed, ThreadPool & pool);

} // namespace qwen4
