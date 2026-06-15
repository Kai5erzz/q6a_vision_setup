#!/usr/bin/env bash
# Q6A Prepare QAI AppBuilder Demo with QAIRT SDK
# Fixes qai_libs symlinks and verifies environment.
# Output: ~/q6a_vision_setup/logs/qai_demo_prepare_with_qairt.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai_demo_prepare_with_qairt.txt
VENV=~/q6a_vision_setup/venv/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qairt_env.sh
REPO_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A Prepare QAI Demo with QAIRT SDK"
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

if [ -z "${QNN_SDK_ROOT:-}" ]; then
    echo "[FAIL] QNN_SDK_ROOT not set after loading env"
    exit 1
fi
echo ""

# Step 3: Verify qai_appbuilder
echo "[STEP 3] Verifying qai_appbuilder"
python3 - <<'PY'
import sys
try:
    import qai_appbuilder
    print("qai_appbuilder import: OK")
    print("  module:", qai_appbuilder)
except Exception as e:
    print("qai_appbuilder import: FAILED")
    print("  error:", repr(e))
PY
echo ""

# Step 4: Check repo structure
echo "[STEP 4] Checking repo structure"
if [ ! -d "$REPO_DIR" ]; then
    echo "[FAIL] Repo not found: $REPO_DIR"
    echo "[INFO] Run q6a_install_qai_appbuilder.sh first"
    exit 1
fi
echo "[OK] Repo found: $REPO_DIR"

# Check sample paths
for subdir in samples/linux/python samples/python; do
    if [ -d "$REPO_DIR/$subdir" ]; then
        echo "[OK] $subdir exists"
    else
        echo "[INFO] $subdir does not exist (will create if needed)"
    fi
done
echo ""

# Step 5: Find QNN library directory
echo "[STEP 5] Locating QNN libraries"
QNN_LIB_DIR=""

for candidate in "$QNN_SDK_ROOT/lib/aarch64-oe-linux-gcc11.2" \
                 "$QNN_SDK_ROOT/lib/aarch64-oe-linux-gcc8.2" \
                 "$QNN_SDK_ROOT/lib/aarch64-android" \
                 "$QNN_SDK_ROOT/lib/aarch64-linux"; do
    if [ -d "$candidate" ] && [ -f "$candidate/libQnnHtp.so" ]; then
        QNN_LIB_DIR="$candidate"
        break
    fi
done

if [ -z "$QNN_LIB_DIR" ]; then
    echo "[FAIL] Cannot find QNN library directory with libQnnHtp.so"
    echo "[INFO] Searched under: $QNN_SDK_ROOT/lib/"
    find "$QNN_SDK_ROOT/lib" -name "libQnnHtp.so" 2>/dev/null
    exit 1
fi
echo "[OK] QNN lib dir: $QNN_LIB_DIR"
echo ""

# Step 6: Create/fix qai_libs symlinks
echo "[STEP 6] Creating qai_libs symlinks"
for subdir in samples/linux/python samples/python; do
    TARGET_DIR="$REPO_DIR/$subdir"
    if [ ! -d "$TARGET_DIR" ]; then
        mkdir -p "$TARGET_DIR"
        echo "[INFO] Created: $TARGET_DIR"
    fi

    SYMLINK="$TARGET_DIR/qai_libs"
    rm -f "$SYMLINK"
    ln -sfn "$QNN_LIB_DIR" "$SYMLINK"
    echo "[OK] $SYMLINK → $QNN_LIB_DIR"
done
echo ""

# Step 7: Check hexagon libraries
echo "[STEP 7] Checking hexagon libraries"
HEX_DIR=$(find "$QNN_SDK_ROOT" -type d -name "hexagon-v68" 2>/dev/null | head -1)
if [ -n "$HEX_DIR" ] && [ -d "$HEX_DIR/unsigned" ]; then
    echo "[OK] hexagon-v68/unsigned exists:"
    ls "$HEX_DIR/unsigned/" 2>/dev/null | head -10
else
    echo "[WARNING] hexagon-v68/unsigned not found"
fi
echo ""

# Step 8: Check yolov8_det demo
echo "[STEP 8] Checking yolov8_det demo"
YOLO_DIR="$REPO_DIR/samples/linux/python/yolov8_det"
if [ -d "$YOLO_DIR" ]; then
    echo "[OK] yolov8_det directory exists"
    ls -la "$YOLO_DIR/"
else
    echo "[WARNING] yolov8_det directory not found"
fi
echo ""

echo "=========================================="
echo "[RESULT] QAI Demo Preparation Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
