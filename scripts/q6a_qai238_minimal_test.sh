#!/usr/bin/env bash
# QAI 2.38 Minimal Import and Environment Test
# Output: ~/q6a_vision_setup/logs/qai238_minimal_test.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai238_minimal_test.txt
VENV=~/q6a_vision_setup/npu/venv_qai238/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qai238_env.sh
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " QAI 2.38 Minimal Test"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Activate venv
echo "[STEP 1] Activating venv_qai238"
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
python3 --version
echo ""

# Step 2: Load environment
echo "[STEP 2] Loading QAI 2.38 environment"
source "$QAIRT_ENV" 2>&1
echo ""

# Step 3: Check environment
echo "[STEP 3] Environment check"
echo "  QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "  ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
echo "  LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo ""

# Step 4: Check device permissions
echo "[STEP 4] Device and permissions"
echo "--- /dev/fastrpc* ---"
ls -l /dev/fastrpc* 2>/dev/null || echo "  (none)"
echo "--- id ---"
id
echo "--- groups ---"
groups
echo ""

# Step 5: Check pip packages
echo "[STEP 5] Pip packages"
pip3 show qai_appbuilder 2>&1 | head -10
echo ""

# Step 6: Import test
echo "[STEP 6] qai_appbuilder import test"
cd "$SAMPLES_DIR" 2>/dev/null || echo "[WARNING] Cannot cd to $SAMPLES_DIR"
python3 - <<'PY'
import sys
print("python:", sys.version)
try:
    import qai_appbuilder
    print("qai_appbuilder import: OK")
    print("module:", qai_appbuilder)
    attrs = [a for a in dir(qai_appbuilder) if not a.startswith('_')]
    print("attributes:", attrs[:50])
    if len(attrs) > 50:
        print("  ... and", len(attrs)-50, "more")
except Exception as e:
    print("qai_appbuilder import: FAILED")
    print("error:", repr(e))
PY
echo ""

# Step 7: Check qai_libs
echo "[STEP 7] qai_libs check"
if [ -L "$SAMPLES_DIR/qai_libs" ]; then
    echo "  symlink: $(readlink "$SAMPLES_DIR/qai_libs")"
    if [ -f "$SAMPLES_DIR/qai_libs/libQnnHtp.so" ]; then
        echo "  libQnnHtp.so: OK"
    else
        echo "  libQnnHtp.so: MISSING"
    fi
else
    echo "  qai_libs: not a symlink"
fi
echo ""

echo "=========================================="
echo "[RESULT] Minimal Test Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
