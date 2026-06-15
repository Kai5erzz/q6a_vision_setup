#!/usr/bin/env bash
# Dump all V4L2 camera controls, formats, and settings.
# Usage: bash camera_controls_dump.sh /dev/videoX

set -uo pipefail

DEV="${1:?Usage: $0 /dev/videoX}"
LOG_DIR="$HOME/q6a_vision_setup/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/camera_controls_dump.txt"

{
echo "=========================================="
echo " Camera Controls Dump"
echo " $(date)"
echo "=========================================="
echo "Device: $DEV"
echo ""

if [ ! -e "$DEV" ]; then
    echo "[ERROR] Device $DEV not found!"
    exit 1
fi

echo "--- v4l2-ctl --info ---"
v4l2-ctl -d "$DEV" --info 2>&1
echo ""

echo "--- v4l2-ctl --list-ctrls ---"
v4l2-ctl -d "$DEV" --list-ctrls 2>&1
echo ""

echo "--- v4l2-ctl --list-ctrls-menus ---"
v4l2-ctl -d "$DEV" --list-ctrls-menus 2>&1
echo ""

echo "--- v4l2-ctl --list-formats-ext ---"
v4l2-ctl -d "$DEV" --list-formats-ext 2>&1
echo ""

echo "--- v4l2-ctl --all ---"
v4l2-ctl -d "$DEV" --all 2>&1
echo ""

echo "=========================================="
echo " Done. $(date)"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[OK] Saved to: $LOG_FILE"
