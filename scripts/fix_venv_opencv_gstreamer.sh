#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/q6a_vision_setup}"
VENV="$ROOT/venv"
SITE="$VENV/lib/python3.12/site-packages"

if [ ! -d "$VENV" ]; then
  echo "[ERROR] venv not found: $VENV" >&2
  exit 1
fi

if [ ! -d "$SITE" ]; then
  echo "[ERROR] site-packages not found: $SITE" >&2
  exit 1
fi

echo "[INFO] enabling system site packages in $VENV"
python3 - "$VENV/pyvenv.cfg" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
if "include-system-site-packages = false" in s:
    s = s.replace("include-system-site-packages = false",
                  "include-system-site-packages = true")
elif "include-system-site-packages = true" not in s:
    s += "\ninclude-system-site-packages = true\n"
p.write_text(s)
PY

backup_path() {
  local path="$1"
  local suffix="$2"
  if [ -e "$path" ] && [ ! -e "$path.$suffix" ]; then
    echo "[INFO] backup $path -> $path.$suffix"
    mv "$path" "$path.$suffix"
  fi
}

backup_path "$SITE/cv2" "pip_no_gst_backup"
for p in "$SITE"/opencv_python*.dist-info; do
  [ -e "$p" ] || continue
  backup_path "$p" "pip_no_gst_backup"
done

backup_path "$SITE/numpy" "pip_numpy2_backup"
backup_path "$SITE/numpy.libs" "pip_numpy2_backup"
for p in "$SITE"/numpy-*.dist-info; do
  [ -e "$p" ] || continue
  backup_path "$p" "pip_numpy2_backup"
done

"$VENV/bin/python" - <<'PY'
import cv2
import numpy

print("[OK] numpy", numpy.__version__, numpy.__file__)
print("[OK] cv2", cv2.__version__, cv2.__file__)
print("[OK] GStreamer", "YES" if "GStreamer:                   YES" in cv2.getBuildInformation() else "NO")
PY
