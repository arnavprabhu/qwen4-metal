#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
source_dir="$root/.build/llama-kernel"
revision=59b716523f1ba73be12a9f0f51eb4c072b7fa523
patch="$root/optimizations/llama-moe-59b716523.patch"

if [ ! -d "$source_dir/.git" ]; then
    mkdir -p "$source_dir"
    git -C "$source_dir" init -q
    git -C "$source_dir" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$revision"
    git -C "$source_dir" checkout -q --detach FETCH_HEAD
fi
if [ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]; then
    echo "The existing backend checkout is at a different revision." >&2
    exit 1
fi
if git -C "$source_dir" apply --check "$patch"; then
    git -C "$source_dir" apply "$patch"
elif ! git -C "$source_dir" apply --reverse --check "$patch"; then
    echo "The existing checkout differs from the pinned backend and patch." >&2
    exit 1
fi
cmake -S "$source_dir" -B "$source_dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_UI=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build "$source_dir/build" --target llama-server -j "${QWEN4_BUILD_JOBS:-8}"
