#!/usr/bin/env python3
"""Read the pinned GGUF's metadata without allocating model tensors."""

import argparse
from collections import Counter
import ctypes as c
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/model.json"
BASE_LIBRARY = "/opt/homebrew/opt/ggml/lib/libggml-base.dylib"


class InitParams(c.Structure):
    _fields_ = [("no_alloc", c.c_bool), ("ctx", c.c_void_p)]


def bind(library, name, result, *args):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = args
    return function


def model_paths(directory=None, manifest_path=MANIFEST):
    manifest = json.loads(Path(manifest_path).read_text())
    folder = Path(directory).expanduser() if directory else ROOT / Path(manifest["directory"]).expanduser()
    paths = []
    for shard in manifest["shards"]:
        path = folder / shard["name"]
        try:
            length = path.stat().st_size
        except FileNotFoundError:
            raise ValueError(f"Missing completed GGUF shard {path}") from None
        if length != shard["bytes"]:
            raise ValueError(f"{path.name} is {length:,} bytes, expected {shard['bytes']:,}")
        paths.append((path, shard))
    return manifest, paths


def read_shard(library, path):
    init = bind(library, "gguf_init_from_file", c.c_void_p, c.c_char_p, InitParams)
    handle = init(str(path).encode(), InitParams(True, None))
    if not handle:
        raise ValueError(f"Could not read GGUF metadata from {path}")
    try:
        def get(name, result, *args):
            types = (c.c_int64,) if args else ()
            return bind(library, "gguf_get_" + name, result, c.c_void_p, *types)(handle, *args)

        fields = [
            ("u8", c.c_uint8), ("i8", c.c_int8), ("u16", c.c_uint16),
            ("i16", c.c_int16), ("u32", c.c_uint32), ("i32", c.c_int32),
            ("f32", c.c_float), ("bool", c.c_bool), ("str", c.c_char_p),
            (None, None), ("u64", c.c_uint64), ("i64", c.c_int64), ("f64", c.c_double),
        ]
        metadata = {}
        for i in range(get("n_kv", c.c_int64)):
            key = get("key", c.c_char_p, i).decode()
            if key.startswith("tokenizer."):
                continue
            kind = get("kv_type", c.c_int, i)
            if kind == 9:
                count = get("arr_n", c.c_size_t, i)
                array_kind = get("arr_type", c.c_int, i)
                if array_kind != 8 and count <= 100:
                    _, value_type = fields[array_kind]
                    data = get("arr_data", c.c_void_p, i)
                    metadata[key] = list(c.cast(data, c.POINTER(value_type))[:count])
                continue
            suffix, value_type = fields[kind]
            value = get("val_" + suffix, value_type, i)
            metadata[key] = value.decode() if isinstance(value, bytes) else value

        type_name = bind(library, "ggml_type_name", c.c_char_p, c.c_int)
        tensors = []
        for i in range(get("n_tensors", c.c_int64)):
            dims = get("tensor_ne", c.POINTER(c.c_int64), i)[:4]
            while len(dims) > 1 and dims[-1] == 1:
                dims.pop()
            tensors.append({
                "name": get("tensor_name", c.c_char_p, i).decode(),
                "shape": dims,
                "type": type_name(get("tensor_type", c.c_int, i)).decode(),
                "bytes": get("tensor_size", c.c_size_t, i),
            })
        return metadata, tensors
    finally:
        bind(library, "gguf_free", None, c.c_void_p)(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--ggml-base", default=BASE_LIBRARY)
    parser.add_argument("--verify", action="store_true", help="Hash all model bytes")
    parser.add_argument("--tensors", action="store_true", help="Include every tensor descriptor")
    args = parser.parse_args()
    try:
        manifest, paths = model_paths(args.model_dir)
        library = c.CDLL(args.ggml_base)
        metadata = None
        tensors = []
        for index, (path, shard) in enumerate(paths):
            if args.verify:
                with path.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != shard["sha256"]:
                        raise ValueError(f"Pinned SHA-256 mismatch for {path.name}")
            values, entries = read_shard(library, path)
            if values.get("split.no") != index or values.get("split.count") != len(paths):
                raise ValueError(f"Unexpected GGUF shard metadata in {path.name}")
            metadata = metadata if metadata is not None else values
            tensors.extend(entries)
        if metadata.get("general.architecture") != manifest["architecture"]:
            raise ValueError("GGUF architecture differs from the pinned manifest")
        if len(tensors) != metadata.get("split.tensors.count") or len({t["name"] for t in tensors}) != len(tensors):
            raise ValueError("GGUF shard tensor counts or names disagree")
        sizes = Counter()
        for tensor in tensors:
            sizes[tensor["type"]] += tensor["bytes"]
        result = {
            "revision": manifest["revision"],
            "hashes_verified": args.verify,
            "metadata": metadata,
            "tensor_count": len(tensors),
            "bytes_by_type": dict(sizes),
        }
        if args.tensors:
            result["tensors"] = tensors
        print(json.dumps(result, indent=2))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
