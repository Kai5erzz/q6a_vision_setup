#!/usr/bin/env bash
# Q6A Install QAI AppBuilder
# Follows Radxa official QAI AppBuilder installation guide.
# Output: ~/q6a_vision_setup/logs/qai_appbuilder_install.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai_appbuilder_install.txt
NPU_DIR=~/q6a_vision_setup/npu
VENV=~/q6a_vision_setup/venv/bin/activate
REPO_DIR="$NPU_DIR/ai-engine-direct-helper"
WHEEL_URL="https://github.com/ZIFENG278/ai-engine-direct-helper/releases/download/radxa-dev-2.38.0/qai_appbuilder-2.38.0-cp312-cp312-linux_aarch64.whl"
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A Install QAI AppBuilder"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Activate venv
echo "[STEP 1] Activating venv"
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
echo "[OK] venv activated"
echo ""

# Step 2: Clone ai-engine-direct-helper
echo "[STEP 2] Clone ai-engine-direct-helper"
cd "$NPU_DIR" || exit 1

if [ -d "$REPO_DIR" ]; then
    echo "[INFO] Directory already exists: $REPO_DIR"
    cd "$REPO_DIR"
    echo "--- git status ---"
    git status 2>&1 || echo "(not a git repo)"
    echo "--- git log --oneline -3 ---"
    git log --oneline -3 2>&1 || echo "(no git log)"
else
    if git clone -b radxa-dev https://github.com/ZIFENG278/ai-engine-direct-helper.git "$REPO_DIR" 2>&1; then
        echo "[OK] Cloned ai-engine-direct-helper"
    else
        echo "[FAIL] git clone failed"
        echo "[RESULT] STOPPED - cannot clone repo"
        exit 1
    fi
fi
echo ""

# Step 3: Install official wheel
echo "[STEP 3] Installing qai_appbuilder wheel"
if pip3 install "$WHEEL_URL" 2>&1; then
    echo "[OK] qai_appbuilder wheel installed"
else
    echo "[FAIL] qai_appbuilder wheel install failed"
    echo "[RESULT] STOPPED - wheel install failed"
    exit 1
fi
echo ""

# Step 4: Try installing qcom-qairt packages
echo "[STEP 4] Trying qcom-qnn-sdk-v68 and qcom-genie-sdk-v68"
sudo apt update 2>&1 | tail -3
echo ""

QNN_OK=false
GENIE_OK=false

if sudo apt install -y qcom-qnn-sdk-v68 2>&1; then
    echo "[OK] qcom-qnn-sdk-v68 installed"
    QNN_OK=true
else
    echo "[FAIL] qcom-qnn-sdk-v68 not found"
    echo "  apt-cache policy:"
    apt-cache policy qcom-qnn-sdk-v68 2>&1 || true
fi

if sudo apt install -y qcom-genie-sdk-v68 2>&1; then
    echo "[OK] qcom-genie-sdk-v68 installed"
    GENIE_OK=true
else
    echo "[FAIL] qcom-genie-sdk-v68 not found"
    echo "  apt-cache policy:"
    apt-cache policy qcom-genie-sdk-v68 2>&1 || true
fi

if [ "$QNN_OK" = false ] || [ "$GENIE_OK" = false ]; then
    echo ""
    echo "[INFO] Some QAIRT packages not available."
    echo "[INFO] This is expected if Radxa apt source is not configured."
    echo "[INFO] The official wheel may include necessary libraries."
fi
echo ""

# Step 5: Create qai_libs symlink
echo "[STEP 5] Creating qai_libs symlink"
cd "$REPO_DIR" || exit 1
LIB_DIR="/usr/lib/aarch64-linux-gnu"

if [ -d "$LIB_DIR" ]; then
    mkdir -p samples/python
    rm -f samples/python/qai_libs
    ln -s "$LIB_DIR" samples/python/qai_libs
    echo "[OK] qai_libs symlinked to $LIB_DIR"
    ls -la samples/python/qai_libs
else
    echo "[WARNING] $LIB_DIR does not exist"
fi
echo ""

# Step 6: Create environment script
echo "[STEP 6] Creating NPU environment script"
cat > ~/q6a_vision_setup/scripts/q6a_npu_env.sh << 'ENVEOF'
#!/usr/bin/env bash
# Q6A NPU Environment Variables
export PRODUCT_SOC=6490
export DSP_ARCH=68
export ADSP_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}
ENVEOF
chmod +x ~/q6a_vision_setup/scripts/q6a_npu_env.sh
echo "[OK] Created ~/q6a_vision_setup/scripts/q6a_npu_env.sh"
echo "Contents:"
cat ~/q6a_vision_setup/scripts/q6a_npu_env.sh
echo ""

# Step 7: Verify import
echo "[STEP 7] Verifying qai_appbuilder import"
source ~/q6a_vision_setup/scripts/q6a_npu_env.sh

python3 << 'PY'
import sys
print("python:", sys.version)
try:
    import qai_appbuilder
    print("qai_appbuilder import: OK")
    print("qai_appbuilder:", qai_appbuilder)
    if hasattr(qai_appbuilder, '__version__'):
        print("version:", qai_appbuilder.__version__)
except Exception as e:
    print("qai_appbuilder import: FAILED")
    print(repr(e))
PY
echo ""

echo "=========================================="
echo " QAI AppBuilder Installation Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
