#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
revision=59b716523f1ba73be12a9f0f51eb4c072b7fa523
case "${1:-}" in
    --dflash2)
        source_dir="$root/.build/llama-dflash"
        set -- qwen4-dflash2-next-mix
        ;;
    '')
        source_dir="$root/.build/llama-fast"
        set -- qwen4-mtp-cache-only qwen4-mtp-draft-argmax
        ;;
    *)
        echo "Usage: $0 [--dflash2]" >&2
        exit 2
        ;;
esac

if [ ! -d "$source_dir/.git" ]; then
    mkdir -p "$source_dir"
    git -C "$source_dir" init -q
fi
if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
    upstream=https://github.com/ggml-org/llama.cpp.git
    if git -C "$root/.build/llama-ref" cat-file -e "$revision^{commit}" 2>/dev/null; then
        upstream="$root/.build/llama-ref"
    fi
    git -C "$source_dir" fetch --depth=1 "$upstream" "$revision"
    git -C "$source_dir" checkout -q --detach FETCH_HEAD
fi
if [ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]; then
    echo "The decode backend checkout is at a different revision." >&2
    exit 1
fi
for name in "$@"; do
    patch="$root/optimizations/$name.patch"
    if git -C "$source_dir" apply --check "$patch" 2>/dev/null; then
        git -C "$source_dir" apply "$patch"
    elif ! git -C "$source_dir" apply --reverse --check "$patch"; then
        echo "The decode backend could not apply $name." >&2
        exit 1
    fi
done

cmake -S "$source_dir" -B "$source_dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_UI=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build "$source_dir/build" --target llama-server -j "${QWEN4_BUILD_JOBS:-8}"
