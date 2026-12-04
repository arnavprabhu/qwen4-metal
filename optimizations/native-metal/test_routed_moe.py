#!/usr/bin/env python3
"""Check fused routed experts against separate Metal matvecs on real GGUF shards."""

from contextlib import ExitStack
import ctypes as c
import math
import mmap
import os
import random

from test_matvec import BASE_LIBRARY, DESTINATION, InitParams, KernelAPI, bind, model_paths


class ExpertTensor(c.Structure):
    _fields_ = [("type", c.c_uint32), ("weights", c.c_void_p)]


BLOCK_BYTES = {12: 144, 13: 176, 14: 210}
SELECTED_EXPERTS = (0, 1, 17, 59, 91, 137, 194, 255)
ROUTING_WEIGHTS = tuple((i + 1) / 36 for i in range(8))


def tensors_in_shard(library, path):
    handle = bind(library, "gguf_init_from_file", c.c_void_p, c.c_char_p, InitParams)(
        str(path).encode(), InitParams(True, None))
    if not handle:
        raise RuntimeError(f"Could not read {path.name}")
    try:
        base = bind(library, "gguf_get_data_offset", c.c_size_t, c.c_void_p)(handle)
        find = bind(library, "gguf_find_tensor", c.c_int64, c.c_void_p, c.c_char_p)
        quant = bind(library, "gguf_get_tensor_type", c.c_int, c.c_void_p, c.c_int64)
        offset = bind(library, "gguf_get_tensor_offset", c.c_size_t, c.c_void_p, c.c_int64)
        for layer in (0, 16, 24):
            indices = [find(handle, f"blk.{layer}.ffn_{op}_exps.weight".encode())
                       for op in ("gate", "up", "down")]
            if min(indices) >= 0:
                yield layer, [(quant(handle, i), base + offset(handle, i)) for i in indices]
    finally:
        bind(library, "gguf_free", None, c.c_void_p)(handle)


def reference(api, context, tensors, input, initial):
    output = list(initial)
    for expert, weight in zip(SELECTED_EXPERTS, ROUTING_WEIGHTS):
        gate, up, act = [(c.c_float * 512)() for _ in range(3)]
        down = (c.c_float * 2048)()
        for i, width, rows, x, y in ((0, 2048, 512, input, gate), (1, 2048, 512, input, up),
                                      (2, 512, 2048, act, down)):
            tensor = tensors[i]
            stride = width * rows // 256 * BLOCK_BYTES[tensor.type]
            if i == 2:
                for j, (g, u) in enumerate(zip(gate, up)):
                    act[j] = g / (1 + math.exp(-g)) * u
            assert api.matmul(context, tensor.type, tensor.weights + expert * stride, width, rows, x, y, 1) == 0
        for i, value in enumerate(down):
            output[i] += weight * value
    return output


def check_layer(path, api, fused, descriptors):
    with path.open("rb") as source, ExitStack() as stack:
        tensors = (ExpertTensor * 3)()
        for i, (quant, offset) in enumerate(descriptors):
            base = offset // mmap.PAGESIZE * mmap.PAGESIZE
            length = offset - base + 2048 * 512 * BLOCK_BYTES[quant]
            mapping = stack.enter_context(mmap.mmap(source.fileno(), length, offset=base, access=mmap.ACCESS_COPY))
            tensors[i] = ExpertTensor(quant, c.addressof(c.c_char.from_buffer(mapping)) + offset - base)
        context = c.c_void_p()
        error = c.create_string_buffer(512)
        if api.init(None, c.byref(context), error, len(error)):
            raise RuntimeError(error.value.decode())
        stack.callback(api.destroy, context)
        rng = random.Random(713)
        input = (c.c_float * 2048)(*(rng.uniform(-1, 1) for _ in range(2048)))
        output = (c.c_float * 2048)(*(rng.uniform(-0.1, 0.1) for _ in range(2048)))
        ids = (c.c_uint32 * 8)(*SELECTED_EXPERTS)
        weights = (c.c_float * 8)(*ROUTING_WEIGHTS)
        expected = reference(api, context, tensors, input, output)
        assert fused(context, tensors, ids, weights, input, output) == 0
        for index, (actual, target) in enumerate(zip(output, expected)):
            if not math.isfinite(actual) or abs(actual - target) > 2e-5 + 2e-5 * abs(target):
                raise AssertionError(f"Output {index}: expected {target}, got {actual}")
        print(f"max absolute error {max(abs(x - y) for x, y in zip(output, expected)):.3g}")


def main():
    os.environ["QWEN4_METAL_ROUTED_MOE"] = "1"
    library = c.CDLL(BASE_LIBRARY)
    plugin = c.CDLL(str(DESTINATION / "libqwen4-kernels.dylib"))
    api = bind(plugin, "qwen4_get_kernel_api", c.POINTER(KernelAPI))().contents
    fused = bind(plugin, "qwen4_moe_decode", c.c_int, c.c_void_p, c.POINTER(ExpertTensor),
                 c.POINTER(c.c_uint32), *([c.POINTER(c.c_float)] * 3))
    _, shards = model_paths()
    checked = []
    for path, _ in shards:
        for layer, descriptors in tensors_in_shard(library, path):
            print(f"layer {layer}, quant ids {[q for q, _ in descriptors]}", flush=True)
            check_layer(path, api, fused, descriptors)
            checked.append(layer)
    assert sorted(checked) == [0, 16, 24]


if __name__ == "__main__":
    main()
