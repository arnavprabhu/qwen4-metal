#!/usr/bin/env python3
"""Build an experimental Qwen4 GGUF with its largest Q8_0 projections in Q4_0."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from inspect_gguf import BASE_LIBRARY, ROOT, model_paths, read_shard

PROJECTIONS = {
    "attn_qkv_gate", "ssm_out", "attn_q", "attn_output",
    "hc_attn_down_inject", "hc_ffn_down_inject", "hc_attn_up", "hc_ffn_up",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
}


def quantize_tensor(tensor):
    name = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", tensor["name"])
    return (name is not None and int(name[1]) < 40 and name[2] in PROJECTIONS and
            tensor["type"] == "q8_0" and len(tensor["shape"]) == 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-head", action="store_true",
                        help="Also requantize the shared target and draft vocabulary projection")
    parser.add_argument("--splash", action="store_true",
                        help="Keep fused hyper-connection down/inject projections in Q8_0 for Splash")
    args = parser.parse_args()
    source, shards = model_paths()
    library = ctypes.CDLL(BASE_LIBRARY)
    tensors = [tensor for path, _ in shards for tensor in read_shard(library, path)[1]]
    replacements = {t["name"] for t in tensors if quantize_tensor(t)}
    if args.splash:
        replacements = {name for name in replacements if not name.endswith("_down_inject.weight")}
    if not replacements:
        raise RuntimeError("No compatible dense Q8_0 projections")
    if args.output_head:
        replacements.add("output.weight")
    variant = "Q4-Dense-Head" if args.output_head else "Q4-Dense"
    if args.splash:
        variant += "-Splash"
    destination = ROOT / ".build" / f"qwen4-{variant.lower()}"
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"Qwen4-35B-A3B-{variant}.gguf"
    manifest = destination / "model.json"
    if output.is_file() and manifest.is_file():
        existing = json.loads(manifest.read_text())
        if (existing["revision"] == source["revision"] and existing["replaced_tensors"] == sorted(replacements)
                and existing["shards"][0]["bytes"] == output.stat().st_size):
            print(f"Using the existing {output}")
            return
    if output.exists() or manifest.exists():
        raise FileExistsError(f"Output already exists in {destination}")

    expected = {t["name"]: (t["shape"], "q4_0" if t["name"] in replacements else t["type"]) for t in tensors}
    overrides = destination / "tensor-types.txt"
    overrides.write_text("".join(f"^{re.escape(name)}$={kind}\n" for name, (_, kind) in expected.items()))
    quantizer = ROOT / ".build/qwen4-reference-asset/llama-b12973/llama-quantize"
    with tempfile.TemporaryDirectory(dir=destination, prefix="quant-") as stage:
        temporary = Path(stage) / output.name
        subprocess.run([str(quantizer), "--allow-requantize", "--max-buffer-size", "128",
                        "--tensor-type-file", str(overrides), str(shards[0][0]),
                        str(temporary), "Q4_0", "8"], check=True)
        metadata, produced = read_shard(library, temporary)
        if metadata["general.architecture"] != source["architecture"] or expected != {
                t["name"]: (t["shape"], t["type"]) for t in produced}:
            raise RuntimeError("Unexpected architecture or tensor layout in the derived checkpoint")

        with temporary.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
        details = temporary.with_suffix(".json")
        details.write_text(json.dumps({
            "repository": source["repository"], "revision": source["revision"],
            "architecture": source["architecture"], "directory": str(destination),
            "variant": f"Experimental {variant} re-quantization of selected projections",
            "replaced_tensors": sorted(replacements),
            "shards": [{"name": output.name, "bytes": temporary.stat().st_size, "sha256": checksum}],
        }, indent=2) + "\n")
        temporary.rename(output)
        details.rename(manifest)


if __name__ == "__main__":
    main()
