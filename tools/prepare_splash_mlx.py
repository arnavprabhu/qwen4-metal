#!/usr/bin/env python3
"""Overlay the publisher's tokenizer on the pinned oQ4e weights for Splash."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bench_omlx import ROOT, wait_for_files


def main():
    config = json.loads((ROOT / "configs/omlx.json").read_text())
    original = Path(config["directory"]).expanduser().resolve()
    wait_for_files(config, 0)
    tokenizer = ROOT / ".build/omlx-compat-tokenizer/tokenizer-compat"
    links = {file.name: file for file in original.iterdir() if file.is_file()}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json"):
        path = tokenizer / name
        if not path.is_file():
            raise ValueError(f"Missing publisher tokenizer file {path}")
        links[name] = path

    overlay = ROOT / ".build/splash-oq4e"
    if overlay.exists():
        for name, source in links.items():
            link = overlay / name
            if not link.is_symlink() or link.resolve() != source.resolve():
                raise ValueError(f"Existing overlay in {overlay} has a different source for {name}")
    else:
        with TemporaryDirectory(dir=overlay.parent) as work:
            staging = Path(work) / "model"
            staging.mkdir()
            for name, source in links.items():
                (staging / name).symlink_to(source)
            staging.rename(overlay)
    print(overlay)


if __name__ == "__main__":
    main()
