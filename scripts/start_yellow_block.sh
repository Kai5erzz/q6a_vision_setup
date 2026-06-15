#!/bin/bash
# Start Q6A Yellow Block Detector Web Panel
# Usage: bash ~/q6a_vision_setup/scripts/start_yellow_block.sh

set -e

source ~/q6a_vision_setup/scripts/activate_env.sh

echo ""
echo "[YELLOW] Yellow block detector"
echo "[WEB] http://0.0.0.0:8094/"
echo ""

exec python3 ~/q6a_vision_setup/vision_app/web_yellow_block.py \
    --host 0.0.0.0 \
    --port 8094 \
    --width 1280 \
    --height 720 \
    --fourcc MJPG \
    --fps 60 \
    --preview-width 640 \
    --preview-height 360 \
    --preview-fps 15 \
    --jpeg-quality 70 \
    "$@"
