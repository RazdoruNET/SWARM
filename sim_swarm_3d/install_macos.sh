#!/usr/bin/env bash
# Build PyBullet from source on macOS (new Xcode SDKs) with NumPy support.
set -euo pipefail

PY="${PYTHON:-python3}"

"$PY" -m pip install --upgrade pip setuptools wheel
"$PY" -m pip install "numpy>=1.24" "opencv-python>=4.8"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

"$PY" -m pip download "pybullet>=3.2.5" --no-deps --no-binary=:all: -d "$WORK"
tar -xzf "$WORK"/pybullet-*.tar.gz -C "$WORK"
SRC="$(find "$WORK" -maxdepth 1 -type d -name 'pybullet-*' | head -n 1)"

"$PY" - "$SRC" <<'PY'
import pathlib
import sys

zutil = pathlib.Path(sys.argv[1]) / "examples/ThirdPartyLibs/zlib/zutil.h"
text = zutil.read_text()
old = "#ifndef fdopen\n#define fdopen(fd, mode) NULL /* No fdopen() */\n#endif"
if old in text:
    zutil.write_text(text.replace(old, "/* fdopen() is provided by modern macOS libc */"))
PY

(cd "$SRC" && "$PY" -m pip install . --no-build-isolation)
