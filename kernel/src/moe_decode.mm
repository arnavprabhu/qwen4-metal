// Objective-C++ implementation of the standalone MoE decode wrapper.
// Compile without ARC (the default): buffers are owned by the caller / freed
// explicitly.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "moe_decode.h"

#include <cstdio>
#include <cstring>

struct moe_decode_ctx {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLLibrary>              library;
    id<MTLComputePipelineState> p_router;
    id<MTLComputePipelineState> p_gate_up;
    id<MTLComputePipelineState> p_down;
};

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                 const char * name, char * err, size_t err_len) {
    NSError * e = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        snprintf(err, err_len, "kernel '%s' not found in metallib", name);
        return nil;
    }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) {
        snprintf(err, err_len, "pipeline '%s': %s", name,
                 e ? [[e localizedDescription] UTF8String] : "unknown error");
    }
    return p;
}

extern "C" moe_decode_ctx * moe_decode_create(const char * metallib_path, char * err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    moe_decode_ctx * ctx = new moe_decode_ctx();
    ctx->device = MTLCreateSystemDefaultDevice();
    if (!ctx->device) {
        snprintf(err, err_len, "no Metal device");
        delete ctx;
        return nullptr;
    }
    ctx->queue = [ctx->device newCommandQueue];
    NSError * e = nil;
    NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
    ctx->library = [ctx->device newLibraryWithURL:url error:&e];
    if (!ctx->library) {
        snprintf(err, err_len, "cannot load metallib '%s': %s", metallib_path,
                 e ? [[e localizedDescription] UTF8String] : "unknown error");
        delete ctx;
        return nullptr;
    }
    ctx->p_router  = make_pipeline(ctx->device, ctx->library, "moe_router_top8",    err, err_len);
    ctx->p_gate_up = make_pipeline(ctx->device, ctx->library, "moe_gate_up_swiglu", err, err_len);
    ctx->p_down    = make_pipeline(ctx->device, ctx->library, "moe_down_weighted",  err, err_len);
    if (!ctx->p_router || !ctx->p_gate_up || !ctx->p_down) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

extern "C" void moe_decode_destroy(moe_decode_ctx * ctx) {
    delete ctx;
}

static inline void bind_buf(id<MTLComputeCommandEncoder> enc, const moe_decode_buf * b, int idx) {
    [enc setBuffer:(id<MTLBuffer>) b->buffer offset:b->offset atIndex:idx];
}

extern "C" int moe_decode_encode_router(moe_decode_ctx * ctx, void * command_buffer,
                                        const moe_decode_router * r) {
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>) command_buffer;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx->p_router];
    bind_buf(enc, &r->x,        0);
    bind_buf(enc, &r->gate_inp, 1);
    bind_buf(enc, &r->ids,      2);
    bind_buf(enc, &r->weights,  3);
    [enc setBytes:&r->top_k   length:sizeof(int)   atIndex:4];
    [enc setBytes:&r->w_scale length:sizeof(float) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    return 0;
}

// Encodes gate/up/swiglu and down/weighted-sum into `cb`.
static int encode_experts(moe_decode_ctx * ctx, void * command_buffer, const moe_decode_tensors * t) {
    if (t->top_k < 1 || t->top_k > MOE_DECODE_MAX_TOP_K) {
        fprintf(stderr, "moe_decode: bad top_k %d\n", t->top_k);
        return -1;
    }
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>) command_buffer;

    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->p_gate_up];
        bind_buf(enc, &t->x,         0);
        bind_buf(enc, &t->gate_exps, 1);
        bind_buf(enc, &t->up_exps,   2);
        bind_buf(enc, &t->ids,       3);
        bind_buf(enc, &t->weights,   4);
        bind_buf(enc, &t->act,       5);
        [enc setBytes:&t->top_k length:sizeof(int) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (t->top_k * (MOE_DECODE_FF / 4)), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->p_down];
        bind_buf(enc, &t->down_exps, 0);
        bind_buf(enc, &t->ids,       1);
        bind_buf(enc, &t->act,       2);
        bind_buf(enc, &t->out,       3);
        [enc setBytes:&t->top_k length:sizeof(int) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (MOE_DECODE_HIDDEN / 4), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    return 0;
}

extern "C" int moe_decode_encode_experts(moe_decode_ctx * ctx, void * command_buffer,
                                         const moe_decode_tensors * t) {
    return encode_experts(ctx, command_buffer, t);
}

extern "C" int moe_decode_encode(moe_decode_ctx * ctx, void * command_buffer,
                                 const moe_decode_router * r, const moe_decode_tensors * t) {
    if (moe_decode_encode_router(ctx, command_buffer, r) != 0) return -1;
    return encode_experts(ctx, command_buffer, t);
}

int moe_decode_run_router(moe_decode_ctx * ctx, const moe_decode_router * r) {
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    moe_decode_encode_router(ctx, cb, r);
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusError ? -1 : 0;
}

int moe_decode_run_experts(moe_decode_ctx * ctx, const moe_decode_tensors * t) {
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (encode_experts(ctx, cb, t) != 0) return -1;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "moe_decode: experts command buffer error: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return -1;
    }
    return 0;
}

extern "C" int moe_decode_run(moe_decode_ctx * ctx, const moe_decode_router * r, const moe_decode_tensors * t) {
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (moe_decode_encode(ctx, cb, r, t) != 0) return -1;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "moe_decode: command buffer error: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return -1;
    }
    return 0;
}

extern "C" void * moe_decode_alloc(moe_decode_ctx * ctx, size_t bytes) {
    return (void *) [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

extern "C" void * moe_decode_command_buffer(moe_decode_ctx * ctx) {
    return (void *) [ctx->queue commandBuffer];
}

extern "C" int moe_decode_submit(moe_decode_ctx * ctx, void * command_buffer, double * gpu_us) {
    (void) ctx;
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>) command_buffer;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return -1;
    if (gpu_us) *gpu_us = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
    return 0;
}

extern "C" void moe_decode_free_buffer(moe_decode_ctx * ctx, void * buffer) {
    (void) ctx;
    [(id<MTLBuffer>) buffer release];
}
