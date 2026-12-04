// Quantized tensor primitives used by the CPU reference executor.
//
// The block layouts follow the GGUF/ggml format (MIT, llama.cpp). We implement
// them directly so the engine does not need a graph runtime for its fallback
// path; the Metal plug-in can replace these routines op-for-op.
#pragma once

#include "qwen4/common.h"

namespace qwen4 {
namespace quant {

void dequant_row(uint32_t type, const uint8_t * src, float * dst, int64_t n);
float dot_row(uint32_t type, const uint8_t * src, const float * x, int64_t n);

// Y[t, o] = sum_i X[t, i] * W[o, i], with W row-major in `type`.
// Each weight block is dequantized once and reused for all tokens.
void matmul(uint32_t type, const uint8_t * W, int64_t n_in, int64_t n_out,
            const float * X, float * Y, int64_t n_tokens, ThreadPool & pool);

// Dequantize a 2D slice of an expert matrix (rows [row0,row0+n_rows)) into dst.
void dequant_rows(uint32_t type, const uint8_t * src, int64_t n_in, int64_t row0,
                  int64_t n_rows, float * dst);

// Optional accelerator hook for the dominant quantized matmul. Returns true if
// it handled the call. Used by the Metal kernel plug-in. Must be thread-safe.
using ExternalMatmulFn = bool (*)(uint32_t type, const uint8_t * w, int64_t n_in, int64_t n_out,
                                  const float * x, float * y, int64_t n_tokens);
void set_external_matmul(ExternalMatmulFn fn);
void set_cpu_fast_matmul(ExternalMatmulFn fn);

} // namespace quant
} // namespace qwen4
