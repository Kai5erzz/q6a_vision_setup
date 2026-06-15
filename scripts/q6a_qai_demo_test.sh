#!/usr/bin/env bash
# Q6A QAI AppBuilder Demo Test
# Runs official lightweight demos from ai-engine-direct-helper.
# Output: ~/q6a_vision_setup/logs/qai_demo_test.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai_demo_test.txt
VENV=~/q6a_vision_setup/venv/bin/activate
NPU_ENV=~/q6a_vision_setup/scripts/q6a_npu_env.sh
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A QAI AppBuilder Demo Test"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Activate venv
echo "[STEP 1] Activating venv"
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
echo "[OK] venv activated"
echo ""

# Step 2: Load NPU environment
echo "[STEP 2] Loading NPU environment"
if [ -f "$NPU_ENV" ]; then
    source "$NPU_ENV"
    echo "[OK] NPU env loaded: PRODUCT_SOC=$PRODUCT_SOC DSP_ARCH=$DSP_ARCH"
else
    echo "[WARNING] NPU env script not found, setting defaults"
    export PRODUCT_SOC=6490
    export DSP_ARCH=68
    export ADSP_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu
    export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}
fi
echo ""

# Step 3: Check samples directory
echo "[STEP 3] Checking samples directory"
if [ ! -d "$SAMPLES_DIR" ]; then
    echo "[FAIL] Samples directory not found: $SAMPLES_DIR"
    echo "[INFO] ai-engine-direct-helper may not be cloned yet."
    echo "[INFO] Run q6a_install_qai_appbuilder.sh first."
    echo "[RESULT] STOPPED - samples directory not found"
    exit 1
fi

echo "Available demos:"
ls -d "$SAMPLES_DIR"/*/ 2>/dev/null | xargs -I{} basename {} || echo "(none)"
echo ""

# Step 4: Run lightweight classification demo
echo "[STEP 4] Running lightweight classification demo"
cd "$SAMPLES_DIR" || exit 1

CLASSIFIER_RAN=false
for demo in shufflenet_v2 squeezenet1_1 mobilenet_v2 resnet18; do
    if [ -d "$demo" ] && [ -f "$demo/${demo}.py" ]; then
        echo "--- Running $demo ---"
        if python3 "$demo/${demo}.py" 2>&1; then
            echo "[OK] $demo completed"
            CLASSIFIER_RAN=true
        else
            echo "[FAIL] $demo failed"
        fi
        break
    fi
done

if [ "$CLASSIFIER_RAN" = false ]; then
    echo "[WARNING] No lightweight classification demo found"
    echo "  Checked: shufflenet_v2, squeezenet1_1, mobilenet_v2, resnet18"
    echo "  Available directories:"
    ls -d */ 2>/dev/null || echo "  (none)"
fi
echo ""

# Step 5: Check yolov8_det
echo "[STEP 5] Checking yolov8_det demo"
if [ -d "yolov8_det" ]; then
    echo "--- yolov8_det found ---"
    ls -la yolov8_det/
    echo ""
    if [ -f "yolov8_det/yolov8_det.py" ]; then
        echo "--- Running yolov8_det ---"
        if python3 yolov8_det/yolov8_det.py 2>&1; then
            echo "[OK] yolov8_det completed"
        else
            echo "[FAIL] yolov8_det failed"
        fi
    else
        echo "[WARNING] yolov8_det.py not found in yolov8_det/"
    fi
else
    echo "[INFO] yolov8_det demo directory not found"
    echo "[INFO] This is expected if the demo is not included in this version."
fi
echo ""

echo "=========================================="
echo " QAI AppBuilder Demo Test Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
