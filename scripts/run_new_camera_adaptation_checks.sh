#!/usr/bin/env bash
# One-shot acceptance script for new USB3.0 high-speed camera adaptation.
# Runs all automated checks and saves summary.
# Web panels require manual browser inspection.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$HOME/q6a_vision_setup"
LOG_DIR="$PROJECT_DIR/logs"
SUMMARY="$LOG_DIR/new_camera_adaptation_summary.txt"
mkdir -p "$LOG_DIR"

{
echo "=========================================="
echo " New Camera Adaptation - Acceptance Report"
echo " $(date)"
echo "=========================================="
echo ""

# -------------------------------------------------------
# Step 1: Camera mode enumeration
# -------------------------------------------------------
echo "=========================================="
echo " [1/4] Camera Mode Enumeration"
echo "=========================================="
bash "$SCRIPT_DIR/list_highspeed_camera_modes.sh" 2>&1 | tail -80
echo ""

# -------------------------------------------------------
# Step 2: V4L2 benchmarks
# -------------------------------------------------------
echo "=========================================="
echo " [2/4] V4L2 Pure Sampling Benchmarks"
echo "=========================================="

for MODE in "1280 720 MJPG 200" "1280 720 YUYV 100" "640 480 MJPG 400" "640 480 YUYV 400"; do
    read -r W H FMT FPS <<< "$MODE"
    echo ""
    echo "--- ${W}x${H} ${FMT} ${FPS}fps ---"
    bash "$SCRIPT_DIR/benchmark_highspeed_v4l2.sh" /dev/video2 "$W" "$H" "$FMT" "$FPS" 2>&1 | tail -20
done
echo ""

# -------------------------------------------------------
# Step 3: OpenCV benchmarks
# -------------------------------------------------------
echo "=========================================="
echo " [3/4] OpenCV Sampling Benchmarks"
echo "=========================================="

source "$PROJECT_DIR/scripts/activate_env.sh" 2>/dev/null

for MODE in "1280 720 MJPG 200" "1280 720 YUYV 100" "640 480 MJPG 400" "640 480 YUYV 400"; do
    read -r W H FMT FPS <<< "$MODE"
    echo ""
    echo "--- ${W}x${H} ${FMT} ${FPS}fps ---"
    python3 "$PROJECT_DIR/tests/highspeed_opencv_benchmark.py" \
        --device /dev/video2 \
        --width "$W" --height "$H" \
        --fourcc "$FMT" --fps "$FPS" \
        --duration 5 2>&1 | tail -20
done
echo ""

# -------------------------------------------------------
# Step 4: Web panels - manual check reminders
# -------------------------------------------------------
echo "=========================================="
echo " [4/4] Web Panel Manual Checks Required"
echo "=========================================="
echo ""
echo "The following web panels need manual browser verification:"
echo ""
echo "A) High-Speed Camera WebView:"
echo "   Start: bash ~/q6a_vision_setup/scripts/activate_env.sh"
echo "          python3 ~/q6a_vision_setup/vision_app/web_highspeed_view.py --device /dev/video2 --width 640 --height 480 --fourcc MJPG --fps 400 --port 8090"
echo "   Check: http://<ip>:8090/ - verify capture_fps, preview stream"
echo ""
echo "B) NPU YOLO + High-Speed Camera:"
echo "   Start: bash ~/q6a_vision_setup/scripts/start_web_npu_highspeed.sh"
echo "   Check: http://<ip>:8091/ - verify capture_fps, npu_fps, infer_ms, skipped_frames"
echo ""
echo "C) E2025 Vision:"
echo "   Start: bash ~/q6a_vision_setup/scripts/start_web_e2025.sh"
echo "   Check: http://<ip>:8092/ - verify black_frame, red_target, laser_dot, err_x/err_y"
echo ""

# -------------------------------------------------------
# Summary
# -------------------------------------------------------
echo "=========================================="
echo " Acceptance Complete"
echo " $(date)"
echo "=========================================="
echo ""
echo "Log files in: $LOG_DIR"
echo "  - highspeed_camera_modes.txt"
echo "  - highspeed_v4l2_*.txt"
echo "  - highspeed_opencv_benchmark.csv"
echo ""
echo "Summary: $SUMMARY"

} 2>&1 | tee "$SUMMARY"

echo ""
echo "[OK] Full report saved: $SUMMARY"
