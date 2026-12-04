#!/usr/bin/env python3
"""Compare each Metal format with ggml's scalar reference on pinned model rows."""

import argparse
import ctypes as c
import math
import mmap
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from inspect_gguf import BASE_LIBRARY, InitParams, bind, model_paths

DESTINATION = Path(__file__).resolve().parent / "build"

Init = c.CFUNCTYPE(c.c_int, c.c_char_p, c.POINTER(c.c_void_p), c.c_char_p, c.c_size_t)
Destroy = c.CFUNCTYPE(None, c.c_void_p)
Matmul = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_uint32, c.c_void_p,
                     c.c_int64, c.c_int64, c.POINTER(c.c_float), c.POINTER(c.c_float), c.c_int64)
Dequantize = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(c.c_float), c.c_int64)


class KernelAPI(c.Structure):
    _fields_ = [("abi", c.c_uint32), ("name", c.c_char_p), ("init", Init),
                ("destroy", Destroy), ("matmul", Matmul)]


class QuantTraits(c.Structure):
    _fields_ = [("name", c.c_char_p), ("block", c.c_int64), ("interleave", c.c_int64),
                ("size", c.c_size_t), ("quantized", c.c_bool), ("dequantize", Dequantize)]


def compare(api, context, weights, rows, width, traits, quant, vector_count):
    rng = random.Random(101 + quant)
    source = (c.c_float * (width * vector_count))(*(rng.uniform(-1, 1) for _ in range(width * vector_count)))
    output = (c.c_float * (rows * vector_count))()
    assert api.matmul(context, quant, weights, width, rows, source, output, vector_count) == 0
    row_size = width // traits.block * traits.size
    row_float = (c.c_float * width)()
    max_error = 0.0
    for row in range(rows):
        traits.dequantize(weights + row * row_size, row_float, width)
        for t in range(vector_count):
            expected = sum(x * source[t * width + i] for i, x in enumerate(row_float))
            actual = output[t * rows + row]
            error = abs(expected - actual)
            if not math.isfinite(error) or error > 2e-5 + 2e-5 * abs(expected):
                raise AssertionError(f"{traits.name.decode()} row {row}: expected {expected}, got {actual}")
            max_error = max(max_error, error)
    print(f"{traits.name.decode()}: {rows} rows × {vector_count} vectors, max abs error {max_error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-batch", action="store_true",
                        help="Test Q8_0 with a partial four-token tile")
    args = parser.parse_args()
    if args.prompt_batch:
        os.environ["QWEN4_METAL_BATCH_Q8"] = "1"
    rows_to_check = 513 if args.prompt_batch else 257
    vector_count = 9 if args.prompt_batch else 2
    library = c.CDLL(BASE_LIBRARY)
    plugin = c.CDLL(str(DESTINATION / "libqwen4-kernels.dylib"))
    api = bind(plugin, "qwen4_get_kernel_api", c.POINTER(KernelAPI))().contents
    assert api.abi == 1
    context = c.c_void_p()
    error = c.create_string_buffer(512)
    if api.init(None, c.byref(context), error, len(error)):
        raise RuntimeError(error.value.decode())
    try:
        _, shards = model_paths()
        pending = {8} if args.prompt_batch else {8, 12, 13, 14}
        for path, _ in shards:
            init = bind(library, "gguf_init_from_file", c.c_void_p, c.c_char_p, InitParams)
            handle = init(str(path).encode(), InitParams(True, None))
            if not handle:
                raise RuntimeError(f"Failed to read GGUF {path.name}")
            try:
                data = bind(library, "gguf_get_data_offset", c.c_size_t, c.c_void_p)(handle)
                count = bind(library, "gguf_get_n_tensors", c.c_int64, c.c_void_p)(handle)
                for i in range(count):
                    def get(name, result):
                        return bind(library, "gguf_get_tensor_" + name, result, c.c_void_p, c.c_int64)(handle, i)
                    quant = get("type", c.c_int)
                    if quant not in pending:
                        continue
                    width, rows = get("ne", c.POINTER(c.c_int64))[:2]
                    minimum_width = 512 if args.prompt_batch else 256
                    if width < minimum_width or rows < rows_to_check:
                        continue
                    traits = bind(library, "ggml_get_type_traits", c.POINTER(QuantTraits), c.c_int)(quant).contents
                    offset = data + get("offset", c.c_size_t)
                    base = offset // mmap.PAGESIZE * mmap.PAGESIZE
                    size = offset - base + rows_to_check * width // traits.block * traits.size
                    mapped_size = math.ceil(size / mmap.PAGESIZE) * mmap.PAGESIZE
                    with path.open("rb") as source, mmap.mmap(source.fileno(), mapped_size, offset=base, access=mmap.ACCESS_COPY) as mapping:
                        pointer = c.addressof(c.c_char.from_buffer(mapping)) + offset - base
                        # The plug-in holds a no-copy view until destruction.
                        trial_context = c.c_void_p()
                        if api.init(None, c.byref(trial_context), error, len(error)):
                            raise RuntimeError(error.value.decode())
                        try:
                            compare(api, trial_context, pointer, rows_to_check, width, traits, quant, vector_count)
                        finally:
                            api.destroy(trial_context)
                    pending.remove(quant)
            finally:
                bind(library, "gguf_free", None, c.c_void_p)(handle)
        if pending:
            raise RuntimeError(f"No model tensors found for types {pending}")
    finally:
        api.destroy(context)


if __name__ == "__main__":
    main()
