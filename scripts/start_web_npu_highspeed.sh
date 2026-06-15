#!/usr/bin/env bash
# Start Q6A NPU YOLO + High-Speed Camera Web Panel
# Uses venv_qai238 + QAIRT SDK environment

set -uo pipefail

echo "=========================================="
echo " Starting NPU YOLO + High-Speed Camera"
echo "=========================================="

# Activate NPU venv
source ~/q6a_vision_setup/npu/venv_qai238/bin/activate || {
    echo "[ERROR] Cannot activate venv_qai238"
    exit 1
}

# Load QAIRT environment
source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh || {
    echo "[ERROR] Cannot load QAIRT environment"
    exit 1
}

echo ""
echo "Starting web panel..."
echo "  URL: http://0.0.0.0:8091/"
echo "  Press Ctrl+C to stop"
echo ""

exec python3 ~/q6a_vision_setup/vision_app/web_npu_highspeed_camera.py \
    --host 0.0.0.0 \
    --port 8091 \
    --device /dev/video2 \
    --width 1280 \
    --height 720 \
    --fourcc MJPG \
    --fps 200 \
    --preview-width 640 \
    --preview-height 360 \
    --preview-fps 10 \
    --jpeg-quality 60 \
    --person-only \
    --npu-detect-fps 24 \
    "$@"
