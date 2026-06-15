#!/usr/bin/env bash
# Q6A ResNet50 QAIRT Quick Verification
# Follows Radxa official NPU quick-start tutorial.
# Output: ~/q6a_vision_setup/logs/resnet50_qairt_test.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/resnet50_qairt_test.txt
NPU_DIR=~/q6a_vision_setup/npu
VENV=~/q6a_vision_setup/venv/bin/activate
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A ResNet50 QAIRT Quick Verification"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Activate venv
echo "[STEP 1] Activating venv"
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
echo "[OK] venv activated"
echo ""

# Step 2: Install modelscope
echo "[STEP 2] Installing modelscope"
pip3 install modelscope 2>&1 | tail -5
if python3 -c "import modelscope; print('[OK] modelscope:', modelscope.__version__)" 2>&1; then
    echo "[OK] modelscope installed"
else
    echo "[FAIL] modelscope install failed"
    echo "[RESULT] STOPPED - modelscope download failed"
    exit 1
fi
echo ""

# Step 3: Download official example
echo "[STEP 3] Downloading radxa/resnet50_qairt"
cd "$NPU_DIR" || { echo "[FAIL] Cannot cd to $NPU_DIR"; exit 1; }

if [ -d "resnet50_qairt" ]; then
    echo "[INFO] resnet50_qairt directory already exists, skipping download"
else
    if modelscope download --model radxa/resnet50_qairt --local ./resnet50_qairt 2>&1; then
        echo "[OK] Downloaded resnet50_qairt"
    else
        echo "[FAIL] modelscope download failed"
        echo "[RESULT] STOPPED - modelscope download failed"
        exit 1
    fi
fi
echo ""

# Step 4: Check required files
echo "[STEP 4] Checking required files"
export PRODUCT_SOC=6490
SOC_DIR="resnet50_qairt/${PRODUCT_SOC}"

if [ ! -d "$SOC_DIR" ]; then
    echo "[FAIL] Directory not found: $SOC_DIR"
    echo "[RESULT] STOPPED - qnn-net-run not found"
    exit 1
fi

for f in qnn-net-run libQnnHtp.so "resnet50_aimet_quantized_${PRODUCT_SOC}.bin" test_list.txt; do
    if [ -f "$SOC_DIR/$f" ]; then
        echo "[OK] $f exists"
    else
        echo "[FAIL] $f not found in $SOC_DIR"
        echo "[RESULT] STOPPED - $f not found"
        exit 1
    fi
done
echo ""

# Step 5: Run qnn-net-run
echo "[STEP 5] Running qnn-net-run"
cd "$SOC_DIR" || exit 1
chmod +x qnn-net-run

if ./qnn-net-run \
    --backend ./libQnnHtp.so \
    --retrieve_context "./resnet50_aimet_quantized_${PRODUCT_SOC}.bin" \
    --input_list ./test_list.txt \
    --output_dir output_bin 2>&1; then
    echo "[OK] qnn-net-run completed"
else
    echo "[FAIL] qnn-net-run failed"
    echo "[RESULT] STOPPED - FastRPC / DSP failure"
    exit 1
fi

if [ ! -d "output_bin" ]; then
    echo "[FAIL] output_bin not generated"
    echo "[RESULT] STOPPED - output_bin not generated"
    exit 1
fi
echo "[OK] output_bin generated"
echo ""

# Step 6: Verify output
echo "[STEP 6] Verifying classification results"
cd "$NPU_DIR/resnet50_qairt/scripts" || exit 1

if [ -f "show_resnet50_classifications.py" ]; then
    if python3 show_resnet50_classifications.py \
        --input_list "../${PRODUCT_SOC}/test_list.txt" \
        -o "../${PRODUCT_SOC}/output_bin/" \
        --labels_file ../data/imagenet_classes.txt 2>&1; then
        echo "[OK] Classification verification passed"
    else
        echo "[FAIL] Python verification failed"
        echo "[RESULT] STOPPED - Python verification failed"
        exit 1
    fi
else
    echo "[FAIL] show_resnet50_classifications.py not found"
    echo "[RESULT] STOPPED - Python verification failed"
    exit 1
fi
echo ""

echo "=========================================="
echo "[RESULT] ResNet50 QAIRT Quick Verification PASSED"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
