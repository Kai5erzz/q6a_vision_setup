#!/usr/bin/env bash
# Run QAI 2.38 Lightweight Classification Demos
# Output: ~/q6a_vision_setup/logs/qai238_light_demo.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai238_light_demo.txt
VENV=~/q6a_vision_setup/npu/venv_qai238/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qai238_env.sh
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " QAI 2.38 Lightweight Demo"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Activate
echo "[STEP 1] Activating venv_qai238"
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
python3 --version
echo ""

# Load environment
echo "[STEP 2] Loading QAI 2.38 environment"
source "$QAIRT_ENV" 2>&1
echo ""

# Ensure symlinks
echo "[STEP 3] Ensuring qai_libs symlinks"
LIB_DIR="$QNN_SDK_ROOT/lib/aarch64-oe-linux-gcc11.2"
for dir in "$SAMPLES_DIR" "$SAMPLES_DIR/../python"; do
    if [ -d "$dir" ]; then
        ln -sfn "$LIB_DIR" "$dir/qai_libs"
        echo "  [OK] $dir/qai_libs"
    fi
done
echo ""

# Print environment
echo "[STEP 4] Environment"
echo "  QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "  ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
echo "  LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo ""

# Run demos
echo "[STEP 5] Running lightweight demos"
cd "$SAMPLES_DIR" || { echo "[FAIL] Cannot cd to $SAMPLES_DIR"; exit 1; }

FOUND=false
for demo in shufflenet_v2 squeezenet1_1 efficientnet_b0; do
    if [ -d "$demo" ] && [ -f "$demo/${demo}.py" ]; then
        FOUND=true
        echo ""
        echo "=========================================="
        echo " Running: $demo"
        echo "=========================================="
        START_T=$(date +%s%N)
        if python3 "$demo/${demo}.py" 2>&1; then
            END_T=$(date +%s%N)
            ELAPSED=$(( (END_T - START_T) / 1000000 ))
            echo ""
            echo "[PASS] $demo completed in ${ELAPSED}ms"
        else
            echo ""
            echo "[FAIL] $demo failed"
            echo "--- Last 20 lines ---"
            python3 "$demo/${demo}.py" 2>&1 | tail -20
        fi
        break
    fi
done

if [ "$FOUND" = false ]; then
    echo "[FAIL] No lightweight demo found"
    echo "  Checked: shufflenet_v2, squeezenet1_1, efficientnet_b0"
    echo "  Available:"
    ls -d */ 2>/dev/null | head -20
fi
echo ""

echo "=========================================="
echo " Lightweight Demo Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
