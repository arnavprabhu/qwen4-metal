#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void require(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

template<class Encode>
static double median_gpu_time(id<MTLCommandQueue> queue, Encode encode) {
    std::vector<double> samples;
    for (int trial = 0; trial < 10; ++trial) {
        @autoreleasepool {
            id<MTLCommandBuffer> command = [queue commandBuffer];
            require(command != nil, "Could not allocate a Metal command buffer");
            encode(command);
            [command commit];
            [command waitUntilCompleted];
            require(command.status == MTLCommandBufferStatusCompleted, "Metal command failed");
            const double duration = command.GPUEndTime - command.GPUStartTime;
            require(duration > 0, "Metal did not return valid GPU timestamps");
            if (trial > 0) {
                samples.push_back(duration);
            }
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static double copy_bandwidth(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    const NSUInteger bytes = 512ULL << 20;
    constexpr int copies = 8;
    id<MTLBuffer> a = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    require(a && b, "Could not allocate the blit buffers");
    id<MTLCommandBuffer> setup = [queue commandBuffer];
    id<MTLBlitCommandEncoder> fill = [setup blitCommandEncoder];
    [fill fillBuffer:a range:NSMakeRange(0, bytes) value:0x7d];
    [fill fillBuffer:b range:NSMakeRange(0, bytes) value:0x53];
    [fill endEncoding];
    [setup commit];
    [setup waitUntilCompleted];
    require(setup.status == MTLCommandBufferStatusCompleted, "Could not initialize blit buffers");

    const double seconds = median_gpu_time(queue, [&](id<MTLCommandBuffer> command) {
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        for (int i = 0; i < copies; ++i) {
            [blit copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:bytes];
            std::swap(a, b);
        }
        [blit endEncoding];
    });
    return 2.0 * bytes * copies / seconds / 1e9;
}

static double gemm(id<MTLDevice> device, id<MTLCommandQueue> queue, NSUInteger n) {
    MPSMatrixDescriptor *descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:n
        columns:n rowBytes:n * sizeof(_Float16) dataType:MPSDataTypeFloat16];
    id<MTLBuffer> buffers[3];
    for (id<MTLBuffer> __strong &buffer : buffers) {
        buffer = [device newBufferWithLength:n * descriptor.rowBytes options:MTLResourceStorageModeShared];
        require(buffer != nil, "Could not allocate a GEMM buffer");
        _Float16 *data = static_cast<_Float16 *>(buffer.contents);
        std::fill_n(data, n * n, static_cast<_Float16>(0.03125f));
    }
    MPSMatrix *a = [[MPSMatrix alloc] initWithBuffer:buffers[0] descriptor:descriptor];
    MPSMatrix *b = [[MPSMatrix alloc] initWithBuffer:buffers[1] descriptor:descriptor];
    MPSMatrix *c = [[MPSMatrix alloc] initWithBuffer:buffers[2] descriptor:descriptor];
    MPSMatrixMultiplication *product = [[MPSMatrixMultiplication alloc] initWithDevice:device
        transposeLeft:NO transposeRight:NO resultRows:n resultColumns:n interiorColumns:n alpha:1 beta:0];
    const double seconds = median_gpu_time(queue, [&](id<MTLCommandBuffer> command) {
        [product encodeToCommandBuffer:command leftMatrix:a rightMatrix:b resultMatrix:c];
    });
    const _Float16 *result = static_cast<_Float16 *>(buffers[2].contents);
    require(result[0] == n / 1024.0 && result[n * n - 1] == n / 1024.0, "Incorrect GEMM result");
    return 2.0 * n * n * n / seconds / 1e12;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require(device != nil, "No Metal device available");
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "Could not create a Metal command queue");
        const double bandwidth = copy_bandwidth(device, queue);
        const double small = gemm(device, queue, 4096);
        const double large = gemm(device, queue, 8192);
        std::printf("{\"device\":\"%s\",\"working_set_bytes\":%llu,"
            "\"copy_traffic_gb_s\":%.2f,\"gemm_4096_tflops\":%.2f,\"gemm_8192_tflops\":%.2f}\n",
            device.name.UTF8String, (unsigned long long)device.recommendedMaxWorkingSetSize,
            bandwidth, small, large);
    }
}
