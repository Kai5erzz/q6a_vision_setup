#!/bin/bash
# QNN / QAI AppBuilder Check Script for Q6A (QCS6490)
LOG_FILE="$HOME/q6a_vision_setup/logs/qai_check.txt"
mkdir -p "$(dirname "$LOG_FILE")"

{
echo "=== QNN / QAI AppBuilder Check ==="
echo "Date: $(date)"
echo ""

# 1. Check qcom-qnn-sdk-v68
echo "--- qcom-qnn-sdk-v68 ---"
dpkg -l | grep qcom-qnn-sdk 2>&1
if [ $? -ne 0 ]; then
    echo "[WARN] qcom-qnn-sdk-v68 not installed"
    echo "[INFO] Attempting install..."
    sudo apt update 2>&1 | tail -3
    sudo apt install -y qcom-qnn-sdk-v68 2>&1
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to install qcom-qnn-sdk-v68"
    else
        echo "[OK] qcom-qnn-sdk-v68 installed"
    fi
else
    echo "[OK] qcom-qnn-sdk-v68 found"
fi

# 2. Check qcom-genie-sdk-v68
echo ""
echo "--- qcom-genie-sdk-v68 ---"
dpkg -l | grep qcom-genie-sdk 2>&1
if [ $? -ne 0 ]; then
    echo "[WARN] qcom-genie-sdk-v68 not installed"
    echo "[INFO] Attempting install..."
    sudo apt install -y qcom-genie-sdk-v68 2>&1
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to install qcom-genie-sdk-v68"
    else
        echo "[OK] qcom-genie-sdk-v68 installed"
    fi
else
    echo "[OK] qcom-genie-sdk-v68 found"
fi

# 3. Set and record environment variables
echo ""
echo "--- Environment Variables ---"
export ADSP_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu
echo "export ADSP_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu"
echo "ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"

# 4. Check Python qai_appbuilder
echo ""
echo "--- Python qai_appbuilder import test ---"
PYTHON_VERSION=$(python3 --version 2>&1)
PIP_VERSION=$(python3 -m pip --version 2>&1)
ARCH=$(uname -m)

echo "Python version: $PYTHON_VERSION"
echo "pip version:    $PIP_VERSION"
echo "Architecture:   $ARCH"

python3 -c "import qai_appbuilder; print('[OK] qai_appbuilder version:', qai_appbuilder.__version__)" 2>&1
if [ $? -ne 0 ]; then
    echo ""
    echo "[WARN] qai_appbuilder cannot be imported"
    echo ""
    echo "Diagnostic info:"
    echo "  Python: $PYTHON_VERSION"
    echo "  pip:    $PIP_VERSION"
    echo "  Arch:   $ARCH"
    echo ""
    echo "Recommendation:"
    echo "  Follow Radxa official QAI AppBuilder documentation"
    echo "  Install the matching cp3X wheel for aarch64-linux-gnu"
    echo "  Example: pip install qai_appbuilder-<version>-cp312-cp312-linux_aarch64.whl"
    echo ""
    echo "  Do NOT install from unknown/unofficial sources."
else
    echo "[OK] qai_appbuilder imported successfully"
fi

# 5. Check QNN libraries
echo ""
echo "--- QNN Libraries ---"
find /usr/lib/aarch64-linux-gnu -name "*qnn*" 2>/dev/null | head -10
find /usr/lib/aarch64-linux-gnu -name "*Qnn*" 2>/dev/null | head -10
find /usr/include -name "*qnn*" 2>/dev/null | head -5

echo ""
echo "=== QAI Check Complete ==="
} 2>&1 | tee "$LOG_FILE"
