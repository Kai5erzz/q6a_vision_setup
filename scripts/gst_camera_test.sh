#!/bin/bash
# GStreamer Camera Test for Q6A Vision Setup
# Usage: ./gst_camera_test.sh [device] [width] [height] [fps] [format]

DEVICE="${1:-/dev/video0}"
WIDTH="${2:-1280}"
HEIGHT="${3:-720}"
FPS="${4:-30}"
FORMAT="${5:-MJPG}"

LOG_DIR="$HOME/q6a_vision_setup/logs"
LOG_FILE="$LOG_DIR/gst_camera_test.txt"
mkdir -p "$LOG_DIR"

{
echo "=========================================="
echo " GStreamer Camera Test"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# 1. GStreamer version
echo "=== 1. GStreamer Version ==="
gst-launch-1.0 --version 2>&1 || echo "[FAIL] gst-launch-1.0 not found"
echo ""

# 2. V4L2 devices
echo "=== 2. V4L2 Devices ==="
v4l2-ctl --list-devices 2>&1 || echo "[FAIL] v4l2-ctl not found"
echo ""

# 3. Device formats
echo "=== 3. Device Formats ($DEVICE) ==="
v4l2-ctl --device="$DEVICE" --list-formats-ext 2>&1 | head -30 || echo "[FAIL] Cannot query $DEVICE"
echo ""

# 4. Test GStreamer pipeline
echo "=== 4. GStreamer Pipeline Test ==="
echo "Testing: v4l2src device=$DEVICE ! video/x-raw,width=$WIDTH,height=$HEIGHT,framerate=$FPS/1,format=$FORMAT ! fakesink"

# Try fakesink first (no display needed)
timeout 5 gst-launch-1.0 -e \
    v4l2src device="$DEVICE" ! \
    "video/x-raw,width=$WIDTH,height=$HEIGHT,framerate=$FPS/1,format=$FORMAT" ! \
    fakesink 2>&1 && echo "[OK] GStreamer pipeline works" || echo "[FAIL] GStreamer pipeline failed"

echo ""

# 5. Check available plugins
echo "=== 5. GStreamer Plugins ==="
gst-inspect-1.0 v4l2src 2>&1 | head -5 || echo "[FAIL] v4l2src not available"
echo ""
gst-inspect-1.0 jpegdec 2>&1 | head -3 || echo "[FAIL] jpegdec not available"
echo ""

echo "=========================================="
echo " Test Complete"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[INFO] Log saved to: $LOG_FILE"
