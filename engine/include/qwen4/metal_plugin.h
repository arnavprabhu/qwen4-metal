#pragma once

#include "qwen4/quant.h"
#include "qwen4/kernel_api.h"

#include <string>

namespace qwen4 {

bool metal_plugin_load(const std::string & path, std::string & err);
void metal_plugin_unload();
bool metal_plugin_available();
std::string metal_plugin_name();

bool metal_plugin_matmul(uint32_t type, const uint8_t * w, int64_t n_in, int64_t n_out,
                         const float * x, float * y, int64_t n_tokens);
bool metal_plugin_moe_decode_available();
bool metal_plugin_moe_decode(const qwen4_moe_tensor tensors[3], const uint32_t ids[8],
                             const float weights[8], const float * input, float * output);

} // namespace qwen4
