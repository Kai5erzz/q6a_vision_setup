#!/usr/bin/env bash
# Start NPU YOLO Web Panel in clarity-first mode using camera profile.
# Profile: yolo_clear (1280x720 MJPG 60fps, expected ~35fps)
#
# Override device:  Q6A_CAMERA_DEVICE=/dev/video0 bash start_yolo_clear_npu.sh
# Override FPS:     Q6A_CAMERA_FPS=30 bash start_yolo_clear_npu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Load profile via Python helper
PROFILE_PY="$PROJECT_DIR/vision_app/camera_profiles.py"
eval "$(
    python3 - "$PROFILE_PY" <<'PYEOF' 2>/dev/null
import sys, os
sys.path.insert(0, os.path.dirname(sys.argv[1]))
from camera_profiles import get_profile

p = get_profile("yolo_clear")

# Print profile info to stderr so eval doesn't capture it
import sys as _sys
print("  description:   " + p.get("description", ""), file=_sys.stderr)
print("  use_case:      " + p.get("use_case", ""), file=_sys.stderr)
print("  capture:       {}x{} {} {}fps".format(p["width"], p["height"], p["fourcc"], p["requested_fps"]), file=_sys.stderr)

# Export as shell vars (stdout only)
keys = ["device", "width", "height", "fourcc", "requested_fps",
        "preview_width", "preview_height", "preview_fps", "jpeg_quality", "expected_fps"]
for k in keys:
    print(f"PROFILE_{k.upper()}={p[k]}")
PYEOF
)"

DEVICE="${Q6A_CAMERA_DEVICE:-$PROFILE_DEVICE}"
WIDTH="${Q6A_CAMERA_WIDTH:-$PROFILE_WIDTH}"
HEIGHT="${Q6A_CAMERA_HEIGHT:-$PROFILE_HEIGHT}"
FOURCC="${Q6A_CAMERA_FOURCC:-$PROFILE_FOURCC}"
FPS="${Q6A_CAMERA_FPS:-$PROFILE_REQUESTED_FPS}"
PREVIEW_WIDTH="$PROFILE_PREVIEW_WIDTH"
PREVIEW_HEIGHT="$PROFILE_PREVIEW_HEIGHT"
PREVIEW_FPS="$PROFILE_PREVIEW_FPS"
JPEG_QUALITY="$PROFILE_JPEG_QUALITY"

echo ""
echo "=========================================="
echo " [PROFILE] yolo_clear"
echo " [MODE] clarity first"
echo " [EXPECTED] capture about ${PROFILE_EXPECTED_FPS}FPS, NPU about 20~30FPS"
echo "=========================================="
echo " [DEVICE] $DEVICE"
echo " [CAPTURE] ${WIDTH}x${HEIGHT} ${FOURCC} ${FPS}fps"
echo " [PREVIEW] ${PREVIEW_WIDTH}x${PREVIEW_HEIGHT} @${PREVIEW_FPS}fps q=${JPEG_QUALITY}"
echo "=========================================="
echo ""

# Activate NPU venv
source "$PROJECT_DIR/npu/venv_qai238/bin/activate"
source "$PROJECT_DIR/scripts/q6a_qai238_env.sh"

exec python3 "$PROJECT_DIR/vision_app/web_debug_panel_npu.py" \
    --host 0.0.0.0 \
    --port 8082 \
    --device "$DEVICE" \
    --width "$WIDTH" \
    --height "$HEIGHT" \
    --fourcc "$FOURCC" \
    --fps "$FPS" \
    --preview-width "$PREVIEW_WIDTH" \
    --preview-height "$PREVIEW_HEIGHT" \
    --preview-fps "$PREVIEW_FPS" \
    --jpeg-quality "$JPEG_QUALITY" \
    --person-only \
    --profile-name yolo_clear \
    --profile-use-case "NPU YOLO / person detection" \
    --profile-expected-fps "$PROFILE_EXPECTED_FPS" \
    "$@"
