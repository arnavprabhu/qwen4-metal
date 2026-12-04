#!/usr/bin/env python3
"""Compare Core ML compute placement for one real Qwen4 shared expert."""

import argparse
from collections import Counter
import ctypes as c
import fcntl
import json
from pathlib import Path
import statistics
import sys
import time

import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from benchmark import preflight
from inspect_gguf import BASE_LIBRARY, InitParams, bind, model_paths

LAYER = 0
FIELDS = ("gate", "up", "down")
MODES = (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_GPU, ct.ComputeUnit.CPU_AND_NE)


def weights_from_gguf():
    _, shards = model_paths()
    library = c.CDLL(BASE_LIBRARY)
    init = bind(library, "gguf_init_from_file", c.c_void_p, c.c_char_p, InitParams)
    end = bind(library, "gguf_free", None, c.c_void_p)
    find = bind(library, "gguf_find_tensor", c.c_int64, c.c_void_p, c.c_char_p)
    block = np.dtype([("scale", "<f2"), ("values", "i1", 32)])
    result = {}
    for path, _ in shards:
        handle = init(str(path).encode(), InitParams(True, None))
        if not handle:
            raise RuntimeError(f"Cannot read {path.name}")
        try:
            start = bind(library, "gguf_get_data_offset", c.c_size_t, c.c_void_p)(handle)
            with path.open("rb") as file:
                for field in FIELDS:
                    name = f"blk.{LAYER}.ffn_{field}_shexp.weight"
                    index = find(handle, name.encode())
                    if index < 0:
                        continue

                    def get(suffix, result_type):
                        return bind(library, f"gguf_get_tensor_{suffix}", result_type, c.c_void_p, c.c_int64)(handle, index)

                    ggml_type = get("type", c.c_int)
                    width, rows = get("ne", c.POINTER(c.c_int64))[:2]
                    if ggml_type != 8 or width % 32:
                        raise ValueError(f"{name} is not a Q8_0 matrix")
                    file.seek(start + get("offset", c.c_size_t))
                    data = np.fromfile(file, dtype=block, count=rows * width // 32)
                    matrix = (data["scale"][:, None] * data["values"]).reshape(rows, width)
                    result[field] = matrix.astype(np.float16)
        finally:
            end(handle)
    return tuple(result[field] for field in FIELDS)


def compile_expert(rows, matrices, directory):
    gate, up, down = matrices

    @mb.program(input_specs=[mb.TensorSpec(shape=(rows, gate.shape[1]))], opset_version=ct.target.iOS17)
    def expert(x):
        g = mb.linear(x=x, weight=gate.astype(np.float32))
        u = mb.linear(x=x, weight=up.astype(np.float32))
        a = mb.mul(x=mb.mul(x=g, y=mb.sigmoid(x=g)), y=u)
        return mb.linear(x=a, weight=down.astype(np.float32), name="output")

    model = ct.convert(
        expert, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16, skip_model_load=True,
    )
    archive = directory / f"shared-expert-{rows}.mlpackage"
    model.save(str(archive))
    return ct.models.utils.compile_model(str(archive))


def predict(compiled, shape, matrices, repetitions):
    rng = np.random.default_rng(2026)
    x = rng.normal(0, 0.2, shape).astype(np.float32)
    gate, up, down = (w.astype(np.float32) for w in matrices)
    g = x[:2] @ gate.T
    u = x[:2] @ up.T
    expected = (g / (1 + np.exp(-g)) * u) @ down.T
    result = {}
    for mode in MODES:
        plan = ct.models.compute_plan.MLComputePlan.load_from_path(compiled, compute_units=mode)
        block = plan.model_structure.program.functions["main"].block
        ops = Counter()
        for operation in block.operations:
            op_name = operation.operator_name.rsplit(".", 1)[-1]
            if op_name not in {"linear", "mul", "sigmoid", "silu", "cast"}:
                continue
            usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
            device = type(usage.preferred_compute_device).__name__ if usage else "unassigned"
            ops[f"{op_name}:{device}"] += 1
        model = ct.models.CompiledMLModel(compiled, compute_units=mode)
        times = []
        for _ in range(repetitions + 2):
            start = time.perf_counter()
            output = model.predict({"x": x})["output"]
            times.append((time.perf_counter() - start) * 1000)
        error = np.max(np.abs(output[:2] - expected))
        if not np.isfinite(output).all() or error > 0.025:
            raise RuntimeError(f"Core ML output mismatch in {mode.name}: {error}")
        relative_l2 = np.linalg.norm(output[:2] - expected) / np.linalg.norm(expected)
        result[mode.name] = {
            "preferred_ops": dict(ops), "first_ms": round(times[0], 3),
            "median_ms": round(statistics.median(times[2:]), 3),
            "max_abs_error": float(error), "relative_l2_error": float(relative_l2),
        }
        print(json.dumps({str(shape[0]): {mode.name: result[mode.name]}}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=(128, 512, 1024))
    parser.add_argument("--repetitions", type=int, default=9)
    args = parser.parse_args()
    if any(rows < 1 or rows > 2048 for rows in args.rows) or args.repetitions < 6:
        parser.error("Use 1–2048 rows and at least six timed repetitions")
    directory = ROOT / ".build/ane"
    directory.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".git/qwen4-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight()
        matrices = weights_from_gguf()
        results = {}
        for rows in args.rows:
            model = compile_expert(rows, matrices, directory)
            results[str(rows)] = predict(model, (rows, matrices[0].shape[1]), matrices, args.repetitions)
        (ROOT / "results/ane-shared-expert.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
