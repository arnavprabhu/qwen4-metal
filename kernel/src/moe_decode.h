// C ABI for the Qwen4-35B-A3B MoE decode kernels.
//
// The standalone wrapper (moe_decode.mm) owns a Metal device/queue and a
// precompiled .metallib.  The same kernels are also added to ggml-metal by
// kernel/integration/ so llama.cpp can call them with its own command buffer.
//
// All device buffers must be Metal buffers; offsets are in bytes.  Pointers
// inside moe_decode_tensors are *device* addresses (MTLBuffer.contents +
// offset) and are only used by the synchronous helper.

#ifndef MOE_DECODE_H
#define MOE_DECODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOE_DECODE_HIDDEN   2048
#define MOE_DECODE_FF       512
#define MOE_DECODE_EXPERTS  256
#define MOE_DECODE_MAX_TOP_K 8

typedef struct moe_decode_ctx moe_decode_ctx;

typedef struct {
    void * buffer;   // id<MTLBuffer>
    size_t offset;   // byte offset
} moe_decode_buf;

typedef struct {
    moe_decode_buf x;          // f32 [2048]
    moe_decode_buf gate_exps;  // Q4_K [2048,512,256]
    moe_decode_buf up_exps;    // Q4_K [2048,512,256]
    moe_decode_buf down_exps;  // Q5_K [512,2048,256]
    moe_decode_buf ids;        // i32 [top_k]
    moe_decode_buf weights;    // f32 [top_k]
    moe_decode_buf act;        // f32 [8*512] scratch (router-weighted activations)
    moe_decode_buf out;        // f32 [2048]
    int top_k;
} moe_decode_tensors;

typedef struct {
    moe_decode_buf x;          // f32 [2048]
    moe_decode_buf gate_inp;   // f32 [2048,256]
    moe_decode_buf ids;        // i32 [8]
    moe_decode_buf weights;    // f32 [8]
    int top_k;
    float w_scale;             // hparams.expert_weights_scale (1.0 for Qwen4)
} moe_decode_router;

// Load a .metallib.  Returns NULL on failure and fills err.
moe_decode_ctx * moe_decode_create(const char * metallib_path, char * err, size_t err_len);
void             moe_decode_destroy(moe_decode_ctx * ctx);

// Encode into an existing id<MTLCommandBuffer> (pass the ObjC object as void*).
// Returns 0 on success.
int moe_decode_encode_router(moe_decode_ctx * ctx, void * command_buffer, const moe_decode_router * r);
int moe_decode_encode_experts(moe_decode_ctx * ctx, void * command_buffer, const moe_decode_tensors * t);
// Router + experts in one command buffer.
int moe_decode_encode(moe_decode_ctx * ctx, void * command_buffer,
                      const moe_decode_router * r, const moe_decode_tensors * t);

// Convenience for tests: create a command buffer, encode router + experts,
// commit, wait.  `t->ids` and `t->weights` are outputs of the router.
int moe_decode_run(moe_decode_ctx * ctx, const moe_decode_router * r, const moe_decode_tensors * t);
int moe_decode_run_router(moe_decode_ctx * ctx, const moe_decode_router * r);
int moe_decode_run_experts(moe_decode_ctx * ctx, const moe_decode_tensors * t);

// Command-buffer helpers for benchmarks: create one, encode into it, submit
// and (optionally) return the GPU-side duration in microseconds.
void * moe_decode_command_buffer(moe_decode_ctx * ctx);
int    moe_decode_submit(moe_decode_ctx * ctx, void * command_buffer, double * gpu_us);

// Allocate a shared (host-visible) Metal buffer.  For tests/benchmarks.
void * moe_decode_alloc(moe_decode_ctx * ctx, size_t bytes);
void   moe_decode_free_buffer(moe_decode_ctx * ctx, void * buffer);

#ifdef __cplusplus
}
#endif

#endif
