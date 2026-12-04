#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
destination="$root/.build/qwen4-reference-asset"
archive="$destination/llama-b12973.tar.gz"
expected=532a020383a8f6a6431a5ea84bf8c65e5cfa8e6be6a89d1f6ef40d5a283b366e
url=https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-macos-arm64.tar.gz

if [ "$(uname -s)-$(uname -m)" != "Darwin-arm64" ]; then
    echo "The pinned reference binary requires Apple Silicon macOS." >&2
    exit 1
fi

mkdir -p "$destination"
check_archive() {
    printf '%s  %s\n' "$expected" "$1" | shasum -a 256 -c
}

if [ -f "$archive" ]; then
    check_archive "$archive"
else
    temporary=$(mktemp "$destination/download.XXXXXX")
    trap 'rm -f "$temporary"' EXIT
    curl --fail --silent --show-error --location --retry 2 "$url" --output "$temporary"
    check_archive "$temporary"
    mv "$temporary" "$archive"
fi
tar -xzf "$archive" -C "$destination"
"$destination/llama-b12973/llama-server" --version
