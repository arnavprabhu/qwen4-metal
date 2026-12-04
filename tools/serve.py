#!/usr/bin/env python3
"""Start a pinned loopback Qwen4 GGUF server with a benchmark configuration."""

import argparse
import json
import os
from pathlib import Path
import sys

from config_env import backend_environment
from inspect_gguf import ROOT, model_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "best-config.json")
    parser.add_argument("--model-dir", help="Override the directory with the configured GGUF files")
    parser.add_argument("--port", type=int, help="Override the loopback port")
    args = parser.parse_args()
    port = args.port
    if port is not None and not (1 <= port <= 65535):
        parser.error("--port must be between 1 and 65535")
    try:
        config = json.loads(args.config.read_text())
        if config.get("engine") == "splash":
            from splash_backend import splash_launch

            flags, environment = splash_launch(config, model_dir=args.model_dir, port=port)
            os.execve(flags[0], flags, environment)
        _, shards = model_paths(args.model_dir, ROOT / config.get("model_manifest", "configs/model.json"))
        executable = ROOT / Path(config["server"]).expanduser()
        if not executable.is_file():
            raise ValueError(f"Missing executable {executable}. See the corresponding build command in README.md")
        environment = backend_environment(config)
        flags = [
            str(executable), "--model", str(shards[0][0]), "--host", "127.0.0.1",
            "--port", str(port or config["port"]), "--ctx-size", str(config["context"]),
            "--parallel", str(config["parallel"]), "--alias", config.get("model_alias", "Qwen4-35B-A3B-UD-Q4_K_XL"),
            *config["args"],
        ]
        os.execve(executable, flags, environment)
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
