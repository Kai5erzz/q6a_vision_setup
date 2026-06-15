#!/usr/bin/env bash
# Run QAI 2.38 YOLOv8 Detection Demo
# Output: ~/q6a_vision_setup/logs/qai238_yolov8_det.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai238_yolov8_det.txt
VENV=~/q6a_vision_setup/npu/venv_qai238/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qai238_env.sh
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " QAI 2.38 YOLOv8 Detection Demo"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Activate
echo "[STEP 1] Activating venv_qai238"
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
python3 --version
echo ""

# Step 2: Load environment
echo "[STEP 2] Loading QAI 2.38 environment"
source "$QAIRT_ENV" 2>&1
echo ""

# Step 3: Ensure symlinks
echo "[STEP 3] Ensuring qai_libs symlinks"
LIB_DIR="$QNN_SDK_ROOT/lib/aarch64-oe-linux-gcc11.2"
for dir in "$SAMPLES_DIR" "$SAMPLES_DIR/../python"; do
    if [ -d "$dir" ]; then
        ln -sfn "$LIB_DIR" "$dir/qai_libs"
    fi
done
echo "[OK] symlinks set"
echo ""

# Step 4: Install/confirm dependencies
echo "[STEP 4] Checking dependencies"
pip3 install requests tqdm qai-hub py3_wget opencv-python numpy pillow 2>&1 | tail -3
echo ""

# Step 5: Print environment
echo "[STEP 5] Environment"
echo "  QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "  ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
echo "  LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo ""

# Step 6: Run yolov8_det
echo "=========================================="
echo "[STEP 6] Running yolov8_det"
echo "=========================================="
cd "$SAMPLES_DIR" || { echo "[FAIL] Cannot cd to $SAMPLES_DIR"; exit 1; }

if [ ! -d "yolov8_det" ]; then
    echo "[FAIL] yolov8_det directory not found"
    exit 1
fi

if [ ! -f "yolov8_det/yolov8_det.py" ]; then
    echo "[FAIL] yolov8_det.py not found"
    exit 1
fi

echo ""
START_T=$(date +%s%N)
python3 yolov8_det/yolov8_det.py 2>&1
RET=$?
END_T=$(date +%s%N)
ELAPSED=$(( (END_T - START_T) / 1000000 ))
echo ""

if [ $RET -eq 0 ]; then
    echo "[PASS] yolov8_det completed in ${ELAPSED}ms"
else
    echo "[FAIL] yolov8_det exited with code $RET after ${ELAPSED}ms"
fi
echo ""

# Step 7: Extract key metrics from output
echo "=========================================="
echo "[STEP 7] Key Metrics Summary"
echo "=========================================="
echo "(See full log for details)"
echo ""

echo "=========================================="
echo " YOLOv8 Detection Demo Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
