#!/bin/bash
# Run All Checks - Q6A Vision Setup
# Runs all verification scripts and saves output to logs/

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$HOME/q6a_vision_setup/logs"
mkdir -p "$LOG_DIR"

echo "============================================"
echo "  Q6A Vision Setup - Running All Checks"
echo "============================================"
echo "Date: $(date)"
echo ""

# 1. System check
echo "[1/6] System check..."
{
    echo "=== uname -a ==="
    uname -a
    echo ""
    echo "=== /etc/os-release ==="
    cat /etc/os-release
    echo ""
    echo "=== Python ==="
    python3 --version
    echo ""
    echo "=== pip ==="
    python3 -m pip --version
    echo ""
    echo "=== /dev/video* ==="
    ls -la /dev/video* 2>&1
    echo ""
    echo "=== CAN devices ==="
    ip link show type can 2>&1
    echo ""
    echo "=== OpenCV ==="
    python3 -c "import cv2; print('OpenCV:', cv2.__version__)" 2>&1
    echo ""
    echo "=== FastRPC ==="
    dpkg -l | grep -E 'fastrpc|libcdsprpc' 2>&1
    which fastrpc_test 2>&1 || echo "fastrpc_test not found"
    echo ""
    echo "=== QNN/QAI ==="
    dpkg -l | grep -E 'qcom-qnn|qcom-genie' 2>&1
} > "$LOG_DIR/system_check.txt" 2>&1
echo "  -> $LOG_DIR/system_check.txt"

# 2. List cameras
echo "[2/6] Listing cameras..."
bash "$SCRIPT_DIR/list_cameras.sh" > "$LOG_DIR/camera_list.txt" 2>&1
echo "  -> $LOG_DIR/camera_list.txt"

# 3. OpenCV check
echo "[3/6] OpenCV check..."
python3 "$SCRIPT_DIR/../tests/opencv_check.py" > "$LOG_DIR/opencv_check.txt" 2>&1
echo "  -> $LOG_DIR/opencv_check.txt"

# 4. Camera test
echo "[4/6] Camera test (50 frames)..."
python3 "$SCRIPT_DIR/../tests/camera_test.py" --save > "$LOG_DIR/camera_test.txt" 2>&1
echo "  -> $LOG_DIR/camera_test.txt"

# 5. NPU check
echo "[5/6] NPU / FastRPC check..."
bash "$SCRIPT_DIR/npu_check.sh" > "$LOG_DIR/npu_check.txt" 2>&1
echo "  -> $LOG_DIR/npu_check.txt"

# 6. QAI check
echo "[6/6] QNN / QAI check..."
bash "$SCRIPT_DIR/qai_check.sh" > "$LOG_DIR/qai_check.txt" 2>&1
echo "  -> $LOG_DIR/qai_check.txt"

echo ""
echo "============================================"
echo "  All checks complete!"
echo "  Logs saved to: $LOG_DIR/"
echo "============================================"
echo ""
ls -la "$LOG_DIR/"
