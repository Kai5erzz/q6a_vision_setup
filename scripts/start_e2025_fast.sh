#!/usr/bin/env bash
# Start E2025 Vision Web Panel in target-only mode using camera profile.
# Profile: e2025_fast (640x480 MJPG 200fps, expected ~100fps)
#
# Default mode: target-only (border + rings + center, no laser)
# Full mode:    --full-e2025 (add laser detection)
#
# Override device:  Q6A_CAMERA_DEVICE=/dev/video0 bash start_e2025_fast.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Load profile via Python helper (suppress print statements)
PROFILE_PY="$PROJECT_DIR/vision_app/camera_profiles.py"

# Get profile data using a clean Python script
read -r PROFILE_DEVICE PROFILE_WIDTH PROFILE_HEIGHT PROFILE_FOURCC PROFILE_REQUESTED_FPS \
        PROFILE_PREVIEW_WIDTH PROFILE_PREVIEW_HEIGHT PROFILE_PREVIEW_FPS \
        PROFILE_JPEG_QUALITY PROFILE_EXPECTED_FPS < <(
    python3 - "$PROFILE_PY" <<'PYEOF' 2>/dev/null
import sys, os
sys.path.insert(0, os.path.dirname(sys.argv[1]))
from camera_profiles import load_profiles

profiles = load_profiles()
p = profiles.get("e2025_fast", {})
print(f"{p.get('device', '/dev/video2')} {p.get('width', 640)} {p.get('height', 480)} "
      f"{p.get('fourcc', 'MJPG')} {p.get('requested_fps', 200)} "
      f"{p.get('preview_width', 640)} {p.get('preview_height', 480)} "
      f"{p.get('preview_fps', 15)} {p.get('jpeg_quality', 65)} {p.get('expected_fps', 100)}")
PYEOF
)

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
echo " [E2025] Target-Only Mode"
echo " [MODE] border + rings + center (no laser)"
echo " [EXPECTED] capture high FPS, traditional vision"
echo "=========================================="
echo " [DEVICE] $DEVICE"
echo " [CAPTURE] ${WIDTH}x${HEIGHT} ${FOURCC} ${FPS}fps"
echo " [PREVIEW] ${PREVIEW_WIDTH}x${PREVIEW_HEIGHT} @${PREVIEW_FPS}fps q=${JPEG_QUALITY}"
echo "=========================================="
echo ""
echo " Tip: Add --full-e2025 to enable laser detection"
echo ""

# Activate main venv
source "$PROJECT_DIR/scripts/activate_env.sh"

exec python3 "$PROJECT_DIR/vision_app/web_e2025_vision.py" \
    --host 0.0.0.0 \
    --port 8092 \
    --device "$DEVICE" \
    --width "$WIDTH" \
    --height "$HEIGHT" \
    --fourcc "$FOURCC" \
    --fps "$FPS" \
    --preview-width "$PREVIEW_WIDTH" \
    --preview-height "$PREVIEW_HEIGHT" \
    --preview-fps "$PREVIEW_FPS" \
    --jpeg-quality "$JPEG_QUALITY" \
    --target-only \
    --profile-name e2025_fast \
    --profile-use-case "E-problem target-only mode" \
    --profile-expected-fps "$PROFILE_EXPECTED_FPS" \
    "$@"
