#pragma once

#include "qwen4/engine.h"

#include <random>
#include <vector>

namespace qwen4 {

int32_t sample_token(std::vector<float> & logits, const SamplingParams & sp,
                     const std::vector<int32_t> & recent, std::mt19937_64 & rng);

} // namespace qwen4
