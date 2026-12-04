"""Construct the local, pinned Splash launch for a Qwen4 DFlash2 profile."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from inspect_gguf import ROOT, model_paths


def shorter_draft(source, revision, block):
    cfg = json.loads((source / "config.json").read_text())
    if not isinstance(block, int) or not 2 <= block < cfg["block_size"]:
        raise ValueError(f"Invalid draft block size {block}")
    cfg["block_size"] = cfg["dflash_config"]["block_size"] = block
    folder = ROOT / ".build" / "splash-drafts" / f"{revision}-{block}"
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "model.safetensors"
    source_weights = source / weights.name
    try:
        weights.symlink_to(source_weights)
    except FileExistsError:
        if weights.resolve() != source_weights.resolve():
            raise ValueError(f"Unexpected draft weight file {weights}") from None
    with NamedTemporaryFile(dir=folder, mode="w", delete=False) as handle:
        json.dump(cfg, handle, indent=2)
        temporary = Path(handle.name)
    temporary.replace(folder / "config.json")
    return folder


def splash_launch(config, *, model_dir=None, port=None):
    draft = json.loads((ROOT / config["draft_manifest"]).read_text())
    draft_dir = Path(draft["directory"]).expanduser()
    for file in draft["files"]:
        path = draft_dir / file["name"]
        if not path.is_file() or path.stat().st_size != file["bytes"]:
            raise ValueError(f"Missing or incomplete DFlash2 input {path}")
    if "draft_block_size" in config:
        draft_dir = shorter_draft(draft_dir, draft["revision"], config["draft_block_size"])
    if config.get("mlx_directory"):
        target = Path(model_dir or config["mlx_directory"]).expanduser()
    else:
        _, shards = model_paths(model_dir, ROOT / config.get("model_manifest", "configs/model.json"))
        target = shards[0][0] if len(shards) == 1 else shards[0][0].parent
    flags = [
        str(Path(config["server"]).expanduser()), "serve", "--model", config["model_id"],
        "--model-dir", str(target), "--draft-model", str(draft_dir),
        "--offline", "--host", "127.0.0.1", "--port", str(port or config["port"]),
        "--max-context", str(config["context"]),
        "--max-concurrent-requests", str(config["parallel"]), *config["args"],
    ]
    env = os.environ.copy()
    env["SPLASH_DATA_DIR"] = str(ROOT / ".build/splash-data")
    return flags, env
