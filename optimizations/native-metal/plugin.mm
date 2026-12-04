#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4/kernel_api.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unistd.h>

struct Format {
    uint32_t type;
    uint32_t bytes;
    uint32_t width;
    const char *function;
};

static constexpr Format formats[] = {
    {8, 34, 32, "q8_rows"},
    {12, 144, 256, "q4_rows"},
    {13, 176, 256, "q5_rows"},
    {14, 210, 256, "q6_rows"},
};

struct WeightRegion {
    id<MTLBuffer> buffer;
    size_t span;
};

struct qwen4_kernel_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipelines[sizeof(formats) / sizeof(formats[0])];
    id<MTLBuffer> input;
    id<MTLBuffer> output;
    std::unordered_map<uintptr_t, WeightRegion> weight_views;
    std::mutex lock;
};

static int init(const char *path, qwen4_kernel_ctx **target, char *err, size_t capacity) {
    @autoreleasepool {
        auto context = std::make_unique<qwen4_kernel_ctx>();
        context->device = MTLCreateSystemDefaultDevice();
        context->queue = [context->device newCommandQueue];
        NSString *library_path = path ? [NSString stringWithUTF8String:path] : nil;
        if (!library_path) {
            Dl_info info = {};
            if (dladdr(reinterpret_cast<const void *>(&qwen4_get_kernel_api), &info)) {
                NSString *binary = [NSString stringWithUTF8String:info.dli_fname];
                library_path = [[binary stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"matvec.metallib"];
            }
        }
        NSError *error = nil;
        id<MTLLibrary> library = library_path ? [context->device newLibraryWithURL:[NSURL fileURLWithPath:library_path] error:&error] : nil;
        if (!context->queue || !library) {
            if (err && capacity) {
                std::snprintf(err, capacity, "Could not initialize the Metal plug-in: %s",
                    error ? error.localizedDescription.UTF8String : "device or library unavailable");
            }
            return 1;
        }
        for (size_t i = 0; i < std::size(formats); ++i) {
            id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:formats[i].function]];
            if (function) {
                context->pipelines[i] = [context->device newComputePipelineStateWithFunction:function error:&error];
            }
            if (!context->pipelines[i] || context->pipelines[i].threadExecutionWidth != 32) {
                if (err && capacity) {
                    std::snprintf(err, capacity, "Metal pipeline %s is unavailable", formats[i].function);
                }
                return 1;
            }
        }
        *target = context.release();
        return 0;
    }
}

static void destroy(qwen4_kernel_ctx *context) {
    delete context;
}

static int matmul(qwen4_kernel_ctx *context, uint32_t type, const void *weights,
                  int64_t n_in, int64_t n_out, const float *x, float *y, int64_t tokens) {
    if (n_in < 256 || n_in > 16384 || n_out < 256 || n_out > 262144 || tokens < 1 || tokens > 4) {
        return 1;
    }
    size_t format = 0;
    while (format < std::size(formats) && formats[format].type != type) {
        ++format;
    }
    if (format == std::size(formats) || n_in % formats[format].width || !weights || !x || !y) {
        return 1;
    }
    const uint32_t shape[] = {uint32_t(n_in / formats[format].width), uint32_t(n_out)};
    const size_t length = size_t(shape[0]) * formats[format].bytes * size_t(n_out);
    const size_t page = size_t(getpagesize());
    const uintptr_t address = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t base = address - address % page;
    const size_t offset = address - base;
    const size_t span = (length + offset + page - 1) / page * page;
    const size_t input_bytes = size_t(n_in) * size_t(tokens) * sizeof(float);
    const size_t output_bytes = size_t(n_out) * size_t(tokens) * sizeof(float);

    std::lock_guard lock(context->lock);
    @autoreleasepool {
        auto entry = context->weight_views.find(base);
        if (entry == context->weight_views.end() || entry->second.span < span) {
            id<MTLBuffer> view = [context->device newBufferWithBytesNoCopy:reinterpret_cast<void *>(base)
                length:span options:MTLResourceStorageModeShared deallocator:nil];
            if (!view) {
                return 1;
            }
            if (context->weight_views.size() >= 1024) {
                context->weight_views.clear();
            }
            entry = context->weight_views.insert_or_assign(base, WeightRegion{view, span}).first;
        }
        if (context->input.length < input_bytes) {
            context->input = [context->device newBufferWithLength:input_bytes options:MTLResourceStorageModeShared];
        }
        if (context->output.length < output_bytes) {
            context->output = [context->device newBufferWithLength:output_bytes options:MTLResourceStorageModeShared];
        }
        if (!context->input || !context->output) {
            return 1;
        }
        std::memcpy(context->input.contents, x, input_bytes);
        id<MTLCommandBuffer> command = [context->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            return 1;
        }
        [encoder setComputePipelineState:context->pipelines[format]];
        [encoder setBuffer:entry->second.buffer offset:offset atIndex:0];
        [encoder setBuffer:context->input offset:0 atIndex:1];
        [encoder setBuffer:context->output offset:0 atIndex:2];
        [encoder setBytes:shape length:sizeof(shape) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(n_out) + 3) / 4, size_t(tokens), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            return 1;
        }
        std::memcpy(y, context->output.contents, output_bytes);
        return 0;
    }
}

extern "C" const qwen4_kernel_api *qwen4_get_kernel_api() {
    static const qwen4_kernel_api api = {
        QWEN4_KERNEL_ABI_VERSION, "M5 Pro Metal quantized rows", init, destroy, matmul,
        nullptr, nullptr, nullptr, nullptr,
    };
    return &api;
}
