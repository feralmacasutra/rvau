#!/usr/bin/env bash
# RVAU macOS / Linux bootstrap:  bash scripts/setup_unix.sh [--accelerator cpu] [--dev]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=""
for v in python3.12 python3.11 python3.13 python3; do
  if command -v "$v" >/dev/null 2>&1 && "$v" -c 'import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)'; then
    PY="$v"; break
  fi
done
[ -n "$PY" ] || { echo "Python 3.11-3.13 not found (macOS: brew install python@3.12)"; exit 1; }
if [ "$(uname)" = "Linux" ] && ! ldconfig -p 2>/dev/null | grep -q libportaudio; then
  echo "Note: libportaudio2 not found; sounddevice may fail. Debian/Ubuntu: sudo apt install libportaudio2"
fi
set +e
"$PY" setup_env.py "$@"
code=$?
set -e
echo "Re-run the check any time with: .venv/bin/python -m rvau.system.doctor --latency-test"
exit $code
