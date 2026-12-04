#!/usr/bin/env python3
"""Create a separate oMLX compatibility entry using symlinks to pinned oQ4e weights."""

import json
from pathlib import Path
import shutil
import tempfile

from bench_omlx import ROOT, client, query, wait_for_files


def write_json(directory, name, value):
    (directory / name).write_text(json.dumps(value, indent=2) + "\n")


def main():
    config = json.loads((ROOT / "configs/omlx.json").read_text())
    original = Path(config["directory"]).expanduser().resolve()
    wait_for_files(config, 0)
    tokenizer = ROOT / ".build/omlx-compat-tokenizer/tokenizer-compat"
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (tokenizer / name).is_file():
            raise RuntimeError(f"Missing pinned base-model tokenizer file {name}")

    alias = original.with_name(original.name + "-Qwen4Exp-compat")
    if not alias.exists():
        # Complete the entry before oMLX can discover it.
        with tempfile.TemporaryDirectory(prefix=".qwen4-compat-", dir=original.parent) as temp:
            staging = Path(temp) / "model"
            staging.mkdir()
            weights = {"model.safetensors.index.json", "generation_config.json"}
            weights.update(p.name for p in original.glob("*.safetensors"))
            for name in sorted(weights):
                (staging / name).symlink_to(original / name)
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json"):
                if (tokenizer / name).is_file():
                    shutil.copyfile(tokenizer / name, staging / name)
            model = json.loads((original / "config.json").read_text())
            if model.get("model_type") != "qwen4_moe":
                raise RuntimeError("Unexpected source model type")
            model["model_type"] = "qwen4_exp"
            model["architectures"] = ["Qwen4ExpForConditionalGeneration"]
            model["text_config"]["model_type"] = "qwen4_exp_text"
            model["vision_config"]["model_type"] = "qwen4_exp_vision"
            write_json(staging, "config.json", model)
            for name in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
                processor = json.loads((original / name).read_text())
                processor.pop("auto_map", None)
                processor["processor_class"] = "Qwen3VLProcessor"
                write_json(staging, name, processor)
            staging.rename(alias)
    print(alias)

    request = client()
    health = query(request, "/health")
    if health["engine_pool"]["loaded_count"] != 0:
        raise RuntimeError("oMLX is serving a loaded model. Finish that run before refreshing its catalog.")
    query(request, "/admin/api/reload", {})
    put = lambda path, data: request(path, data, method="PUT")
    query(put, f"/admin/api/models/{alias.name}/settings", {"mtp_enabled": True})


if __name__ == "__main__":
    main()
