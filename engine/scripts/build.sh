#!/usr/bin/env bash
# Build the native Qwen4 engine. No model weights are touched.
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD_DIR="${BUILD_DIR:-build}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"
cmake -S . -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j "$JOBS"
echo "built: $BUILD_DIR/qwen4-server $BUILD_DIR/qwen4-forward-test $BUILD_DIR/qwen4-inspect"
