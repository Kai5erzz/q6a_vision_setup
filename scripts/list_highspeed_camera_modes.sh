#!/usr/bin/env bash
# List all high-speed camera modes via V4L2
# Usage: bash ~/q6a_vision_setup/scripts/list_highspeed_camera_modes.sh

set -uo pipefail

LOG_DIR="$HOME/q6a_vision_setup/logs"
LOG_FILE="$LOG_DIR/highspeed_camera_modes.txt"
mkdir -p "$LOG_DIR"

{
echo "=========================================="
echo " High-Speed Camera Mode Enumeration"
echo " $(date)"
echo "=========================================="
echo ""

echo "--- lsusb ---"
lsusb 2>/dev/null || echo "(lsusb not available)"
echo ""

echo "--- /dev/video* devices ---"
ls -la /dev/video* 2>/dev/null || echo "(no video devices)"
echo ""

echo "--- v4l2-ctl --list-devices ---"
v4l2-ctl --list-devices 2>/dev/null || echo "(v4l2-ctl not available)"
echo ""

for DEV in /dev/video*; do
    [ -e "$DEV" ] || continue
    echo "=========================================="
    echo " Device: $DEV"
    echo "=========================================="
    echo ""

    echo "--- v4l2-ctl --info -d $DEV ---"
    v4l2-ctl -d "$DEV" --info 2>/dev/null || echo "(failed)"
    echo ""

    echo "--- v4l2-ctl --list-formats-ext -d $DEV ---"
    v4l2-ctl -d "$DEV" --list-formats-ext 2>/dev/null || echo "(failed)"
    echo ""

    echo "--- v4l2-ctl --all -d $DEV (trimmed) ---"
    v4l2-ctl -d "$DEV" --all 2>/dev/null | head -60 || echo "(failed)"
    echo ""
done

echo ""
echo "=========================================="
echo " Done. $(date)"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[OK] Saved to: $LOG_FILE"
