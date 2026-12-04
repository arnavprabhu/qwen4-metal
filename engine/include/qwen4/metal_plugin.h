#pragma once

#include "qwen4/quant.h"

#include <string>

namespace qwen4 {

bool metal_plugin_load(const std::string & path, std::string & err);
void metal_plugin_unload();
bool metal_plugin_available();
std::string metal_plugin_name();

bool metal_plugin_matmul(uint32_t type, const uint8_t * w, int64_t n_in, int64_t n_out,
                         const float * x, float * y, int64_t n_tokens);

} // namespace qwen4
