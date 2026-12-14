#!/usr/bin/env bash
# Build installer/build/RVAU-Setup.exe (runs on Linux or macOS with makensis,
# or on Windows with NSIS + Git Bash).
#   apt install nsis unzip zip   |   brew install makensis
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
BUILD="$HERE/build"
VERSION="${VERSION:-$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$ROOT/pyproject.toml" | head -1)}"
UV_URL="https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"

rm -rf "$BUILD/app"
mkdir -p "$BUILD/app"

# 1) App files: source only, no environments, user data or caches.
( cd "$ROOT" && tar cf - \
    --exclude='./.venv' --exclude='./.git' --exclude='./dist' --exclude='./.github' --exclude='./installer/build' --exclude='./third_party/*' \
    --exclude='./models/*' --exclude='./data/*' --exclude='./logs/*' --exclude='./ffmpeg' \
    --exclude='./downloads' --exclude='__pycache__' --exclude='.pytest_cache' \
    --exclude='.ruff_cache' --exclude='.mypy_cache' --exclude='./tests' --exclude='*.pyc' . ) \
  | ( cd "$BUILD/app" && tar xf - )
rm -rf "$BUILD/app/installer/build"

# 2) uv.exe (Astral, MIT/Apache-2.0): installs Python without admin rights.
if [ ! -f "$BUILD/uv.exe" ]; then
  tmp="$(mktemp -d)"
  curl -fsSL "$UV_URL" -o "$tmp/uv.zip"
  unzip -q -o "$tmp/uv.zip" uv.exe -d "$BUILD"
  rm -rf "$tmp"
fi

# 3) Compile.
cd "$HERE"
makensis -V2 -DVERSION="$VERSION" -DSRC="build/app" rvau.nsi
ls -la "$BUILD/RVAU-Setup.exe"
