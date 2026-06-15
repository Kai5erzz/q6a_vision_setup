#!/usr/bin/env bash
# Q6A Run QAI AppBuilder Demos with QAIRT SDK
# Output: ~/q6a_vision_setup/logs/qai_demos_with_qairt.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai_demos_with_qairt.txt
VENV=~/q6a_vision_setup/venv/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qairt_env.sh
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A Run QAI AppBuilder Demos"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Activate venv
echo "[STEP 1] Activating venv"
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
echo "[OK] venv activated"
echo ""

# Step 2: Load QAIRT environment
echo "[STEP 2] Loading QAIRT environment"
if [ -f "$QAIRT_ENV" ]; then
    source "$QAIRT_ENV" 2>&1
else
    echo "[FAIL] QAIRT env script not found"
    exit 1
fi
echo ""

# Step 3: Print environment
echo "[STEP 3] Environment"
echo "  QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "  QAIRT_SDK_ROOT=$QAIRT_SDK_ROOT"
echo "  ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
echo "  LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "  PRODUCT_SOC=$PRODUCT_SOC"
echo "  DSP_ARCH=$DSP_ARCH"
python3 --version 2>&1
echo ""

# Step 4: Check samples directory
echo "[STEP 4] Checking samples directory"
if [ ! -d "$SAMPLES_DIR" ]; then
    echo "[FAIL] Samples directory not found: $SAMPLES_DIR"
    exit 1
fi
echo "[OK] Samples directory: $SAMPLES_DIR"
echo ""

# Step 5: Run lightweight classification demo
echo "[STEP 5] Running lightweight classification demo"
cd "$SAMPLES_DIR" || exit 1

CLASSIFIER_RAN=false
for demo in shufflenet_v2 squeezenet1_1 efficientnet_b0; do
    if [ -d "$demo" ] && [ -f "$demo/${demo}.py" ]; then
        echo ""
        echo "=========================================="
        echo "--- Running: $demo"
        echo "=========================================="
        if python3 "$demo/${demo}.py" 2>&1; then
            echo ""
            echo "[OK] $demo completed successfully"
            CLASSIFIER_RAN=true
        else
            echo ""
            echo "[FAIL] $demo failed"
            echo "--- Debug info ---"
            echo "QNN_SDK_ROOT=$QNN_SDK_ROOT"
            echo "ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
            echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
            # Check if qai_libs exists
            if [ -L "qai_libs" ]; then
                echo "qai_libs → $(readlink qai_libs)"
            else
                echo "qai_libs: not a symlink"
            fi
        fi
        break
    fi
done

if [ "$CLASSIFIER_RAN" = false ]; then
    echo "[WARNING] No lightweight classification demo found"
    echo "  Checked: shufflenet_v2, squeezenet1_1, efficientnet_b0"
fi
echo ""

# Step 6: Run yolov8_det demo
echo "=========================================="
echo "[STEP 6] Running yolov8_det demo"
echo "=========================================="
cd "$SAMPLES_DIR" || exit 1

if [ -d "yolov8_det" ] && [ -f "yolov8_det/yolov8_det.py" ]; then
    echo ""
    echo "--- Running: yolov8_det ---"
    if python3 yolov8_det/yolov8_det.py 2>&1; then
        echo ""
        echo "[OK] yolov8_det completed successfully"
    else
        echo ""
        echo "[FAIL] yolov8_det failed"
        echo ""
        echo "--- Debug info ---"
        echo "QNN_SDK_ROOT=$QNN_SDK_ROOT"
        echo "QAIRT_SDK_ROOT=$QAIRT_SDK_ROOT"
        echo "ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
        echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
        echo ""
        echo "--- qai_libs ---"
        if [ -L "qai_libs" ]; then
            echo "qai_libs → $(readlink qai_libs)"
            ls -la "$(readlink qai_libs)/libQnnHtp.so" 2>/dev/null || echo "libQnnHtp.so not found in qai_libs"
        else
            echo "qai_libs: not a symlink"
        fi
        echo ""
        echo "--- libQnnHtp.so search ---"
        find "$QNN_SDK_ROOT" -name "libQnnHtp.so" 2>/dev/null || echo "not found"
    fi
else
    echo "[INFO] yolov8_det demo not found"
fi
echo ""

echo "=========================================="
echo " QAI AppBuilder Demos Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
