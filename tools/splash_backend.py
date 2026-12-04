"""Construct the local, pinned Splash launch for a Qwen4 DFlash2 profile."""

import json
from pathlib import Path

from config_env import backend_environment
from inspect_gguf import ROOT, model_paths


def splash_launch(config, *, model_dir=None, port=None):
    draft = json.loads((ROOT / config["draft_manifest"]).read_text())
    draft_dir = Path(draft["directory"]).expanduser()
    for file in draft["files"]:
        path = draft_dir / file["name"]
        if not path.is_file() or path.stat().st_size != file["bytes"]:
            raise ValueError(f"Missing or incomplete DFlash2 input {path}")
    if config.get("mlx_directory"):
        target = Path(model_dir).expanduser() if model_dir else ROOT / Path(config["mlx_directory"]).expanduser()
    else:
        _, shards = model_paths(model_dir, ROOT / config.get("model_manifest", "configs/model.json"))
        target = shards[0][0] if len(shards) == 1 else shards[0][0].parent
    flags = [
        str(ROOT / Path(config["server"]).expanduser()), "serve", "--model", config["model_id"],
        "--model-dir", str(target), "--draft-model", str(draft_dir),
        "--offline", "--host", "127.0.0.1", "--port", str(port or config["port"]),
        "--max-context", str(config["context"]),
        "--max-concurrent-requests", str(config["parallel"]), *config["args"],
    ]
    env = backend_environment(config)
    env["SPLASH_DATA_DIR"] = str(ROOT / ".build/splash-data")
    return flags, env
