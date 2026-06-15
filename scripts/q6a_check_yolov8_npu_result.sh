#!/usr/bin/env bash
# Q6A Check YOLOv8 NPU Demo Results
# Parses yolov8_det demo output for key metrics.
# Output: ~/q6a_vision_setup/logs/yolov8_npu_result_summary.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/yolov8_npu_result_summary.txt
DEMO_LOG=~/q6a_vision_setup/logs/qai_demos_with_qairt.txt
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A YOLOv8 NPU Result Summary"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Check if demo log exists
if [ ! -f "$DEMO_LOG" ]; then
    echo "[WARNING] Demo log not found: $DEMO_LOG"
    echo "[INFO] Run q6a_run_qai_demos_with_qairt.sh first"
fi

# Check for output images
echo "=== 1. Output Files ==="
OUTPUT_DIR="$SAMPLES_DIR/yolov8_det"
if [ -d "$OUTPUT_DIR" ]; then
    echo "--- yolov8_det directory ---"
    ls -la "$OUTPUT_DIR/" 2>/dev/null

    # Check for output images
    echo ""
    echo "--- Output images ---"
    find "$OUTPUT_DIR" -name "*.jpg" -o -name "*.png" -o -name "*.bmp" 2>/dev/null | head -10
    find "$SAMPLES_DIR" -maxdepth 2 -name "*output*" -o -name "*result*" 2>/dev/null | head -10
else
    echo "[INFO] yolov8_det directory not found"
fi
echo ""

# Parse demo log for metrics
echo "=== 2. Demo Log Analysis ==="
if [ -f "$DEMO_LOG" ]; then
    echo "--- Model load ---"
    grep -iE "model.*load|load.*model|success|fail|error" "$DEMO_LOG" 2>/dev/null | head -10 || echo "(no matches)"

    echo ""
    echo "--- Inference ---"
    grep -iE "infer|inference|time|latency|ms|elapsed" "$DEMO_LOG" 2>/dev/null | head -10 || echo "(no matches)"

    echo ""
    echo "--- Detection ---"
    grep -iE "detect|detection|count|object|bbox|class" "$DEMO_LOG" 2>/dev/null | head -10 || echo "(no matches)"

    echo ""
    echo "--- Errors ---"
    grep -iE "error|fail|traceback|exception" "$DEMO_LOG" 2>/dev/null | head -20 || echo "(no matches)"
else
    echo "[INFO] No demo log to parse"
fi
echo ""

# Check if yolov8_det succeeded
echo "=== 3. Result Assessment ==="
if [ -f "$DEMO_LOG" ]; then
    if grep -qi "yolov8_det completed successfully" "$DEMO_LOG"; then
        echo "[PASS] yolov8_det demo completed successfully"
    elif grep -qi "yolov8_det failed" "$DEMO_LOG"; then
        echo "[FAIL] yolov8_det demo failed"
        echo ""
        echo "--- Last error lines ---"
        grep -A5 -iE "fail|error|traceback" "$DEMO_LOG" 2>/dev/null | tail -20
    else
        echo "[INFO] yolov8_det result unclear from log"
    fi
else
    echo "[INFO] No demo log available"
fi
echo ""

echo "=========================================="
echo " YOLOv8 NPU Result Summary Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
