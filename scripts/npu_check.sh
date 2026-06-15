#!/bin/bash
# NPU / FastRPC Check Script for Q6A (QCS6490)
LOG_FILE="$HOME/q6a_vision_setup/logs/npu_check.txt"
mkdir -p "$(dirname "$LOG_FILE")"

{
echo "=== NPU / FastRPC Check ==="
echo "Date: $(date)"
echo ""

# 1. Check fastrpc_test binary
echo "--- fastrpc_test ---"
if command -v fastrpc_test &>/dev/null; then
    echo "[OK] fastrpc_test found: $(which fastrpc_test)"
else
    echo "[WARN] fastrpc_test not found in PATH"
fi

# 2. Check installed packages
echo ""
echo "--- FastRPC packages ---"
dpkg -l | grep -E 'fastrpc|libcdsprpc' 2>&1
if [ $? -ne 0 ]; then
    echo "[WARN] No fastrpc/libcdsprpc packages found"
fi

# 3. Try to install if missing
echo ""
echo "--- Attempting install if missing ---"
if ! dpkg -l | grep -q fastrpc-test; then
    echo "[INFO] fastrpc-test not installed, attempting install..."
    sudo apt update 2>&1 | tail -3
    sudo apt install -y fastrpc libcdsprpc1 fastrpc-test 2>&1
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to install fastrpc-test"
        echo "[INFO] This may not be available in the current apt repos"
    else
        echo "[OK] fastrpc-test installed successfully"
    fi
else
    echo "[OK] fastrpc-test already installed"
fi

# 4. Run fastrpc_test
echo ""
echo "--- fastrpc_test -a v68 ---"
if command -v fastrpc_test &>/dev/null; then
    fastrpc_test -a v68 2>&1
    RESULT=$?
    echo ""
    if [ $RESULT -eq 0 ]; then
        echo "[OK] fastrpc_test -a v68 passed (exit code: $RESULT)"
    else
        echo "[WARN] fastrpc_test -a v68 returned exit code: $RESULT"
    fi
else
    echo "[SKIP] fastrpc_test binary not available"
fi

# 5. Check DSP devices
echo ""
echo "--- DSP / ADSP devices ---"
ls -la /dev/cdsprpc-smd 2>&1 || echo "[INFO] /dev/cdsprpc-smd not found"
ls -la /dev/adsprpc-smd 2>&1 || echo "[INFO] /dev/adsprpc-smd not found"

# 6. Check ADSP library path
echo ""
echo "--- ADSP_LIBRARY_PATH ---"
echo "ADSP_LIBRARY_PATH=${ADSP_LIBRARY_PATH:-not set}"
ls /usr/lib/aarch64-linux-gnu/libcdsp* 2>&1 || echo "[INFO] No libcdsp* in /usr/lib/aarch64-linux-gnu"

echo ""
echo "=== NPU Check Complete ==="
} 2>&1 | tee "$LOG_FILE"
