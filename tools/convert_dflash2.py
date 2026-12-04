#!/usr/bin/env python3
"""Convert the pinned RadixArk draft for llama.cpp, borrowing the target vocabulary."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

from inspect_gguf import ROOT, model_paths


def write_parameters(writer, cfg):
    draft = cfg["dflash_config"]
    layers = cfg["num_hidden_layers"]
    writer.add_name("RadixArk Qwen4-35B-A3B DFlash2")
    writer.add_context_length(cfg["max_position_embeddings"])
    writer.add_embedding_length(cfg["hidden_size"])
    writer.add_feed_forward_length(cfg["intermediate_size"])
    writer.add_block_count(layers)
    writer.add_head_count(cfg["num_attention_heads"])
    writer.add_head_count_kv(cfg["num_key_value_heads"])
    writer.add_key_length(cfg["head_dim"])
    writer.add_value_length(cfg["head_dim"])
    writer.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    writer.add_rope_freq_base(cfg["rope_theta"])
    writer.add_rope_dimension_count(cfg["head_dim"])
    writer.add_rope_dimension_sections([cfg["head_dim"] // 2, 0, 0, 0])
    writer.add_block_size(draft["block_size"])
    writer.add_conv_kernel_size(draft["conv_kernel_size"])
    writer.add_conv_group_size(draft["conv_group_size"])
    writer.add_selector_rank(draft["selector_rank"])
    writer.add_selector_top_k(draft["selector_top_k"])
    writer.add_target_layers([i + 1 for i in draft["target_layer_ids"]])
    writer.add_mask_token_id(draft["mask_token_id"])
    writer.add_causal_attention(cfg["is_causal"])
    writer.add_sliding_window(cfg["sliding_window"])
    writer.add_sliding_window_pattern([kind == "sliding_attention" for kind in cfg["layer_types"]])


def write_weights(writer, source, config, quant, gguf, np):
    mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.DFLASH, config["num_hidden_layers"])
    with source.open("rb") as file:
        length, = struct.unpack("<Q", file.read(8))
        if length > 2**20:
            raise ValueError("Unexpected safetensors header length")
        header = json.loads(file.read(length))
    for name, info in header.items():
        if name == "__metadata__":
            continue
        base = "model." + name
        if name.endswith("_codebook"):
            base += ".weight"
        target = mapping.get_name(base, try_suffixes=(".weight", ".bias"))
        if not target or info["dtype"] != "BF16":
            raise ValueError(f"Unexpected RadixArk tensor {name}")
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        if end - start != 2 * np.prod(shape) or end + length + 8 > source.stat().st_size:
            raise ValueError(f"Invalid safetensors bounds for {name}")
        bits = np.memmap(source, mode="r", offset=8 + length + start, dtype="<u2", shape=shape)
        if len(shape) == 2 and quant == gguf.GGMLQuantizationType.BF16:
            writer.add_tensor(target, bits.view(np.uint8).reshape(*shape[:-1], shape[-1] * 2), raw_dtype=quant)
        else:
            data = (bits.astype(np.uint32) << 16).view(np.float32)
            if len(shape) == 2 and shape[-1] % 32 == 0:
                writer.add_tensor(target, gguf.quantize(data, quant), raw_dtype=quant)
            else:
                writer.add_tensor(target, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", default="q8_0", choices=("bf16", "q8_0", "q4_0"))
    parser.add_argument("--llama-source", type=Path, default=ROOT / ".build/llama-dflash")
    args = parser.parse_args()
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    import gguf
    import numpy as np

    manifest = json.loads((ROOT / "configs/dflash2-draft.json").read_text())
    draft = Path(manifest["directory"]).expanduser()
    for item in manifest["files"]:
        with (draft / item["name"]).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Pinned draft checksum differs for {item['name']}")

    _, shards = model_paths()
    original = gguf.GGUFReader(str(shards[0][0]))
    config = json.loads((draft / "config.json").read_text())
    destination = ROOT / ".build/dflash2-gguf"
    destination.mkdir(exist_ok=True)
    output = destination / f"Qwen4-35B-A3B-DFlash2-{args.type}.gguf"
    quant = gguf.GGMLQuantizationType[args.type.upper()]
    with TemporaryDirectory(dir=destination) as directory:
        temporary = Path(directory) / output.name
        writer = gguf.GGUFWriter(temporary, "dflash", use_temp_file=True)
        write_parameters(writer, config)
        for name, field in original.fields.items():
            if name.startswith("tokenizer.ggml."):
                kind, *subtype = field.types
                writer.add_key_value(name, field.contents(), kind, subtype[0] if subtype else None)
        write_weights(writer, draft / "model.safetensors", config, quant, gguf, np)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=False)
        writer.close()
        temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
