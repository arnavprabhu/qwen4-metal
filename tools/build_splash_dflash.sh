#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
source_dir="$root/.build/splash-source"
release=/opt/homebrew/Cellar/splash/1.7.6/libexec
revision=847c53d85470b526ad7cd7e7893ea25e27c69c4c
patch="$root/optimizations/splash-qwen4-dflash-narrow-draft.patch"

if [ ! -x "$release/python/bin/python3" ]; then
    echo "The pinned Splash 1.7.6 Homebrew runtime is required." >&2
    exit 1
fi
if [ ! -d "$source_dir/.git" ]; then
    git clone --depth 1 --branch 1.7.6 https://github.com/incoai/splash.git "$source_dir"
fi
if [ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]; then
    echo "The Splash source checkout is at a different revision." >&2
    exit 1
fi
if git -C "$source_dir" apply --check "$patch" 2>/dev/null; then
    git -C "$source_dir" apply "$patch"
else
    git -C "$source_dir" apply --reverse --check "$patch"
fi
make -C "$source_dir" -j "${QWEN4_BUILD_JOBS:-8}" all

overlay="$root/.build/splash-dflash"
mkdir -p "$overlay"
cp -R "$source_dir/install" "$source_dir/server" "$overlay/"
cp "$release/release.json" "$overlay/"
ln -sfn "$release/python" "$overlay/python"
ln -sfn "$source_dir/build" "$overlay/engine"
cat > "$overlay/splash" <<'EOF'
#!/bin/sh
set -eu
directory=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1
exec "$directory/python/bin/python3" -u "$directory/install/launcher.py" "$@"
EOF
chmod +x "$overlay/splash"
"$overlay/splash" --version
