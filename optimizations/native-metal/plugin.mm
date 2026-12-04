#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4/kernel_api.h"

#include <cstdio>
#include <cstdlib>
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

struct ExpertFormat {
    uint32_t bytes;
    uint32_t type;
};

struct Routing {
    ExpertFormat tensor[3];
    uint32_t ids[8];
    float weights[8];
};

struct qwen4_kernel_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipelines[sizeof(formats) / sizeof(formats[0])];
    id<MTLComputePipelineState> q8_prompt;
    id<MTLComputePipelineState> routed_gate_up;
    id<MTLComputePipelineState> routed_down;
    id<MTLBuffer> input;
    id<MTLBuffer> output;
    id<MTLBuffer> activation;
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
        if (std::getenv("QWEN4_METAL_BATCH_Q8")) {
            id<MTLFunction> function = [library newFunctionWithName:@"q8_prompt_rows"];
            if (function) {
                context->q8_prompt = [context->device newComputePipelineStateWithFunction:function error:&error];
            }
            if (!context->q8_prompt || context->q8_prompt.threadExecutionWidth != 32) {
                if (err && capacity) {
                    std::snprintf(err, capacity, "Metal pipeline q8_prompt_rows is unavailable");
                }
                return 1;
            }
        }
        if (std::getenv("QWEN4_METAL_ROUTED_MOE")) {
            id<MTLFunction> gate_up = [library newFunctionWithName:@"routed_gate_up"];
            id<MTLFunction> down = [library newFunctionWithName:@"routed_down"];
            if (gate_up && down) {
                context->routed_gate_up = [context->device newComputePipelineStateWithFunction:gate_up error:&error];
                context->routed_down = [context->device newComputePipelineStateWithFunction:down error:&error];
            }
            if (context->routed_gate_up.threadExecutionWidth != 32 || context->routed_down.threadExecutionWidth != 32) {
                if (err && capacity) {
                    std::snprintf(err, capacity, "Metal routed MoE pipelines are unavailable");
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

static id<MTLBuffer> weight_view(qwen4_kernel_ctx *context, const void *weights,
                                 size_t length, size_t &offset) {
    const size_t page = size_t(getpagesize());
    const uintptr_t address = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t base = address - address % page;
    offset = address - base;
    const size_t span = (length + offset + page - 1) / page * page;
    auto entry = context->weight_views.find(base);
    if (entry != context->weight_views.end() && entry->second.span >= span) {
        return entry->second.buffer;
    }
    id<MTLBuffer> view = [context->device newBufferWithBytesNoCopy:reinterpret_cast<void *>(base)
        length:span options:MTLResourceStorageModeShared deallocator:nil];
    if (view) {
        if (context->weight_views.size() >= 1024) {
            context->weight_views.clear();
        }
        context->weight_views.insert_or_assign(base, WeightRegion{view, span});
    }
    return view;
}

static int matmul(qwen4_kernel_ctx *context, uint32_t type, const void *weights,
                  int64_t n_in, int64_t n_out, const float *x, float *y, int64_t tokens) {
    const bool q8_prompt = context->q8_prompt && type == 8 && n_in >= 512 && n_out >= 512 && tokens > 4;
    if (n_in < 256 || n_in > 16384 || n_out < 256 || n_out > 262144 ||
        tokens < 1 || tokens > (q8_prompt ? 128 : 4)) {
        return 1;
    }
    size_t format = 0;
    while (format < std::size(formats) && formats[format].type != type) {
        ++format;
    }
    if (format == std::size(formats) || n_in % formats[format].width || !weights || !x || !y) {
        return 1;
    }
    const uint32_t shape[] = {uint32_t(n_in / formats[format].width), uint32_t(n_out), uint32_t(tokens)};
    const size_t length = size_t(shape[0]) * formats[format].bytes * size_t(n_out);
    const size_t input_bytes = size_t(n_in) * size_t(tokens) * sizeof(float);
    const size_t output_bytes = size_t(n_out) * size_t(tokens) * sizeof(float);

    std::lock_guard lock(context->lock);
    @autoreleasepool {
        size_t offset = 0;
        id<MTLBuffer> view = weight_view(context, weights, length, offset);
        if (context->input.length < input_bytes) {
            context->input = [context->device newBufferWithLength:input_bytes options:MTLResourceStorageModeShared];
        }
        if (context->output.length < output_bytes) {
            context->output = [context->device newBufferWithLength:output_bytes options:MTLResourceStorageModeShared];
        }
        if (!view || !context->input || !context->output) {
            return 1;
        }
        std::memcpy(context->input.contents, x, input_bytes);
        id<MTLCommandBuffer> command = [context->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            return 1;
        }
        [encoder setComputePipelineState:q8_prompt ? context->q8_prompt : context->pipelines[format]];
        [encoder setBuffer:view offset:offset atIndex:0];
        [encoder setBuffer:context->input offset:0 atIndex:1];
        [encoder setBuffer:context->output offset:0 atIndex:2];
        [encoder setBytes:shape length:sizeof(shape) atIndex:3];
        const size_t token_tiles = q8_prompt ? (size_t(tokens) + 3) / 4 : size_t(tokens);
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(n_out) + 3) / 4, token_tiles, 1)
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

extern "C" int qwen4_moe_decode(qwen4_kernel_ctx *context, const qwen4_moe_tensor tensors[3],
                                const uint32_t ids[8], const float weights[8],
                                const float input[2048], float out[2048]) {
    if (!context->routed_gate_up || !context->routed_down) {
        return 1;
    }
    Routing routing = {};
    for (unsigned i = 0; i < 3; ++i) {
        for (const auto &format : formats) {
            if (format.type == tensors[i].type && format.width == 256) {
                routing.tensor[i] = {format.bytes, format.type};
                break;
            }
        }
        if (!routing.tensor[i].bytes || !tensors[i].weights) {
            return 1;
        }
    }
    for (unsigned i = 0; i < 8; ++i) {
        if (ids[i] >= 256 || (i && ids[i] <= ids[i - 1])) {
            return 1;
        }
        routing.ids[i] = ids[i];
        routing.weights[i] = weights[i];
    }

    constexpr size_t vector_bytes = 2048 * sizeof(float);
    constexpr size_t blocks_per_tensor = size_t(2048) * 512 * 256 / 256;
    std::lock_guard lock(context->lock);
    @autoreleasepool {
        id<MTLBuffer> views[3];
        size_t offsets[3];
        for (unsigned i = 0; i < 3; ++i) {
            views[i] = weight_view(context, tensors[i].weights, blocks_per_tensor * routing.tensor[i].bytes, offsets[i]);
            if (!views[i]) return 1;
        }
        if (context->input.length < vector_bytes) {
            context->input = [context->device newBufferWithLength:vector_bytes options:MTLResourceStorageModeShared];
        }
        if (context->output.length < vector_bytes) {
            context->output = [context->device newBufferWithLength:vector_bytes options:MTLResourceStorageModeShared];
        }
        if (!context->activation) {
            context->activation = [context->device newBufferWithLength:8 * 512 * sizeof(float) options:MTLResourceStorageModePrivate];
        }
        if (!context->input || !context->output || !context->activation) return 1;
        std::memcpy(context->input.contents, input, vector_bytes);
        std::memcpy(context->output.contents, out, vector_bytes);

        id<MTLCommandBuffer> command = [context->queue commandBuffer];
        id<MTLComputeCommandEncoder> gate_up = [command computeCommandEncoder];
        if (!gate_up) return 1;
        [gate_up setComputePipelineState:context->routed_gate_up];
        [gate_up setBuffer:views[0] offset:offsets[0] atIndex:0];
        [gate_up setBuffer:views[1] offset:offsets[1] atIndex:1];
        [gate_up setBuffer:context->input offset:0 atIndex:2];
        [gate_up setBuffer:context->activation offset:0 atIndex:3];
        [gate_up setBytes:&routing length:sizeof(routing) atIndex:4];
        [gate_up dispatchThreadgroups:MTLSizeMake(512 / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [gate_up endEncoding];

        id<MTLComputeCommandEncoder> down = [command computeCommandEncoder];
        if (!down) return 1;
        [down setComputePipelineState:context->routed_down];
        [down setBuffer:views[2] offset:offsets[2] atIndex:0];
        [down setBuffer:context->activation offset:0 atIndex:1];
        [down setBuffer:context->output offset:0 atIndex:2];
        [down setBytes:&routing length:sizeof(routing) atIndex:3];
        [down dispatchThreadgroups:MTLSizeMake(2048 / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [down endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) return 1;
        std::memcpy(out, context->output.contents, vector_bytes);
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
