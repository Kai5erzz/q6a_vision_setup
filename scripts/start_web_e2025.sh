#!/usr/bin/env bash
# Start E2025 Vision WebView
# 2025 电赛 E 题视觉面板

set -uo pipefail

echo "=========================================="
echo " Starting E2025 Vision WebView"
echo "=========================================="

# Activate main venv
source ~/q6a_vision_setup/scripts/activate_env.sh || {
    echo "[ERROR] Cannot activate main venv"
    exit 1
}

echo ""
echo "Starting web panel..."
echo "  URL: http://0.0.0.0:8092/"
echo "  Press Ctrl+C to stop"
echo ""

exec python3 ~/q6a_vision_setup/vision_app/web_e2025_vision.py \
    --host 0.0.0.0 \
    --port 8092 \
    --device /dev/video2 \
    --width 1280 \
    --height 720 \
    --fourcc MJPG \
    --fps 200 \
    --preview-width 640 \
    --preview-height 360 \
    --preview-fps 15 \
    --jpeg-quality 65 \
    "$@"
