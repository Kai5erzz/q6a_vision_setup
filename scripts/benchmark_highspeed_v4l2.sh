#!/usr/bin/env bash
# Pure V4L2 high-speed sampling benchmark (no OpenCV, no Web)
# Usage:
#   ./benchmark_highspeed_v4l2.sh /dev/video2 640 480 MJPG 400
#   ./benchmark_highspeed_v4l2.sh /dev/video2 1280 720 MJPG 200
#   ./benchmark_highspeed_v4l2.sh /dev/video2 1280 720 YUYV 100

set -uo pipefail

DEV="${1:?Usage: $0 /dev/videoX W H FMT FPS}"
W="${2:?Missing width}"
H="${3:?Missing height}"
FMT="${4:?Missing format (MJPG/YUYV)}"
FPS="${5:?Missing target FPS}"

LOG_DIR="$HOME/q6a_vision_setup/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/highspeed_v4l2_${W}x${H}_${FMT}_${FPS}.txt"

# Duration: 10 seconds worth of frames
COUNT=$((FPS * 10))
[ "$COUNT" -lt 100 ] && COUNT=100

echo "=========================================="
echo " V4L2 High-Speed Sampling Benchmark"
echo " $(date)"
echo "=========================================="
echo "Device:   $DEV"
echo "Mode:     ${W}x${H} @ ${FMT} ${FPS}fps"
echo "Count:    $COUNT frames"
echo "Log:      $LOG_FILE"
echo ""

{
echo "=========================================="
echo " V4L2 High-Speed Sampling Benchmark"
echo " $(date)"
echo "=========================================="
echo "Device:   $DEV"
echo "Mode:     ${W}x${H} @ ${FMT} ${FPS}fps"
echo "Count:    $COUNT frames"
echo ""

# Check device exists
if [ ! -e "$DEV" ]; then
    echo "[ERROR] Device $DEV not found!"
    exit 1
fi

echo "--- Running v4l2-ctl stream ---"
echo ""

# Map common format names to V4L2 fourcc
V4L2_FMT="$FMT"
case "$FMT" in
    MJPG|MJPEG) V4L2_FMT="MJPG" ;;
    YUYV|YUV|YUY2) V4L2_FMT="YUYV" ;;
esac

v4l2-ctl -d "$DEV" \
    --set-fmt-video=width="$W",height="$H",pixelformat="$V4L2_FMT" \
    --set-parm="$FPS" \
    --stream-mmap=4 \
    --stream-count="$COUNT" \
    --stream-to=/dev/null \
    --stream-poll 2>&1

echo ""
echo "--- Done ---"

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[OK] Saved to: $LOG_FILE"
