#!/usr/bin/env bash
# Create independent QAI 2.38 virtual environment
# Output: ~/q6a_vision_setup/logs/qai238_env_create.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai238_env_create.txt
VENV_DIR=~/q6a_vision_setup/npu/venv_qai238
WHEEL_URL="https://github.com/ZIFENG278/ai-engine-direct-helper/releases/download/radxa-dev-2.38.0/qai_appbuilder-2.38.0-cp312-cp312-linux_aarch64.whl"
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Create QAI 2.38 Environment"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Create venv
echo "[STEP 1] Creating venv at $VENV_DIR"
if [ -d "$VENV_DIR" ]; then
    echo "[INFO] venv already exists, reusing"
else
    python3 -m venv "$VENV_DIR" 2>&1
    if [ $? -ne 0 ]; then
        echo "[FAIL] venv creation failed"
        exit 1
    fi
fi
echo "[OK] venv ready"
echo ""

# Step 2: Activate
echo "[STEP 2] Activating venv"
source "$VENV_DIR/bin/activate"
python3 --version
echo "[OK] activated"
echo ""

# Step 3: Upgrade pip
echo "[STEP 3] Upgrading pip/setuptools/wheel"
python3 -m pip install --upgrade pip setuptools wheel 2>&1 | tail -5
echo "[OK] pip upgraded"
echo ""

# Step 4: Install dependencies
echo "[STEP 4] Installing demo dependencies"
pip3 install requests tqdm qai-hub py3_wget opencv-python numpy pillow 2>&1 | tail -10
echo "[OK] dependencies installed"
echo ""

# Step 5: Uninstall existing qai_appbuilder if any
echo "[STEP 5] Uninstalling existing qai_appbuilder (if any)"
pip3 uninstall -y qai_appbuilder 2>&1 || true
echo ""

# Step 6: Install Radxa official wheel
echo "[STEP 6] Installing Radxa official qai_appbuilder 2.38.0"
echo "  URL: $WHEEL_URL"
if pip3 install "$WHEEL_URL" 2>&1; then
    echo "[OK] qai_appbuilder 2.38.0 installed"
else
    echo "[FAIL] Wheel install failed"
    echo "[INFO] Trying alternative: install from local repo"
    LOCAL_WHEEL=$(find ~/q6a_vision_setup/npu/ai-engine-direct-helper -name "*.whl" 2>/dev/null | head -1)
    if [ -n "$LOCAL_WHEEL" ]; then
        pip3 install "$LOCAL_WHEEL" 2>&1
    else
        echo "[FAIL] No local wheel found either"
        exit 1
    fi
fi
echo ""

# Step 7: Verify version
echo "[STEP 7] Verifying qai_appbuilder"
python3 - <<'PY'
import sys
print("python:", sys.version)
try:
    import qai_appbuilder
    print("qai_appbuilder import: OK")
    print("qai_appbuilder module:", qai_appbuilder)
    try:
        import importlib.metadata as md
        print("qai_appbuilder version:", md.version("qai_appbuilder"))
    except Exception as e:
        print("version query failed:", repr(e))
except Exception as e:
    print("qai_appbuilder import: FAILED")
    print("error:", repr(e))
PY
echo ""

echo "=========================================="
echo "[RESULT] QAI 2.38 Environment Creation Complete"
echo "  venv: $VENV_DIR"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
