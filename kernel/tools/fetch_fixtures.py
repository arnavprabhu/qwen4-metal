#!/usr/bin/env python3
"""Fetch a small, real slice of the UD-Q4_K_XL GGUF for kernel tests.

Downloads only the GGUF header plus 8 experts of blk.0 gate/up/down and the
blk.0 router.  ~17 MB total instead of 36 GB:

    python3 tools/fetch_fixtures.py [--out testdata]

The file is split; blk.0's expert tensors live in shard 1.  Ranges are read
with HTTP Range requests from huggingface.co, so no full download is needed.
"""
import argparse
import json
import os
import struct
import sys
import urllib.request

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
SHARD = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
URL = f"https://huggingface.co/{REPO}/resolve/main/{SHARD}"
HEADER_BYTES = 12 * 1024 * 1024

Q4K_ROW = 2048 // 256 * 144
Q5K_ROW = 512 // 256 * 176


def http_range(start, size):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + size - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if len(data) != size:
        raise RuntimeError(f"range {start}+{size}: got {len(data)} bytes")
    return data


def parse_header(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    assert ver == 3, ver
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    def rd_str():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rd_val(t):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return struct.unpack("<I", f.read(4))[0]
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return bool(struct.unpack("<B", f.read(1))[0])
        if t == 8: return rd_str()
        if t == 9:
            at = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rd_val(at) for _ in range(n)]
        if t == 10: return struct.unpack("<Q", f.read(8))[0]
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError(t)

    for _ in range(n_kv):
        rd_str()
        t = struct.unpack("<I", f.read(4))[0]
        rd_val(t)

    tensors = {}
    for _ in range(n_tensors):
        name = rd_str()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ttype = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        tensors[name] = {"dims": dims, "type": ttype, "offset": off}
    # GGUF pads the start of the tensor data section to general.alignment (32)
    data_start = (f.tell() + 31) // 32 * 32
    return tensors, data_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "testdata"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hdr = os.path.join(args.out, "shard1.header")
    if not os.path.exists(hdr) or os.path.getsize(hdr) < HEADER_BYTES:
        print(f"downloading {HEADER_BYTES/1e6:.0f} MB header ...")
        open(hdr, "wb").write(http_range(0, HEADER_BYTES))

    tensors, data_start = parse_header(hdr)
    print(f"data_start={data_start}")

    need = {
        "gate_exps.bin": ("blk.0.ffn_gate_exps.weight", 8 * 512 * Q4K_ROW),
        "up_exps.bin":   ("blk.0.ffn_up_exps.weight",   8 * 512 * Q4K_ROW),
        "down_exps.bin": ("blk.0.ffn_down_exps.weight", 8 * 2048 * Q5K_ROW),
        "gate_inp.bin":  ("blk.0.ffn_gate_inp.weight",   256 * 2048 * 4),
    }

    meta = {}
    for fname, (tname, size) in need.items():
        t = tensors[tname]
        tt = t["type"]
        if fname.endswith("gate_inp.bin"):
            assert tt == 0, tt  # F32
        elif fname == "down_exps.bin":
            assert tt == 13, tt  # Q5_K
        else:
            assert tt == 12, tt  # Q4_K
        start = data_start + t["offset"]
        print(f"{fname:15s} {tname:32s} type={tt} offset={t['offset']} bytes={size/1e6:.2f} MB")
        data = http_range(start, size)
        with open(os.path.join(args.out, fname), "wb") as f:
            f.write(data)
        meta[fname] = {"tensor": tname, "type": tt, "dims": t["dims"],
                       "offset": t["offset"], "bytes": size}

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"repo": REPO, "shard": SHARD, "data_start": data_start,
                   "top_k": 8, "files": meta}, f, indent=2)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
