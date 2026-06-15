#!/usr/bin/env bash
# Q6A Enable FastRPC
# Attempts to install fastrpc, libcdsprpc1, and fastrpc-test per official docs.
# Output: ~/q6a_vision_setup/logs/fastrpc_test_v68.txt (if test runs)

set -uo pipefail
LOG_DIR=~/q6a_vision_setup/logs
mkdir -p "$LOG_DIR"
TEST_LOG="$LOG_DIR/fastrpc_test_v68.txt"

echo "=========================================="
echo " Q6A Enable FastRPC"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Install fastrpc and libcdsprpc1
echo "[STEP 1] sudo apt update"
sudo apt update 2>&1 | tail -5
echo ""

echo "[STEP 2] sudo apt install -y fastrpc libcdsprpc1"
if sudo apt install -y fastrpc libcdsprpc1 2>&1; then
    echo "[OK] fastrpc and libcdsprpc1 installed"
else
    echo "[WARNING] fastrpc/libcdsprpc1 install had issues (may already be installed)"
fi
echo ""

# Step 3: Try fastrpc-test
echo "[STEP 3] sudo apt install -y fastrpc-test"
if sudo apt install -y fastrpc-test 2>&1; then
    echo "[OK] fastrpc-test installed"
    echo ""

    # Step 4: Run fastrpc_test
    echo "[STEP 4] Running fastrpc_test -a v68"
    echo "--- fastrpc_test -a v68 ---" > "$TEST_LOG"
    echo "--- $(date) ---" >> "$TEST_LOG"
    if fastrpc_test -a v68 2>&1 | tee -a "$TEST_LOG"; then
        echo "[OK] fastrpc_test -a v68 completed"
    else
        echo "[WARNING] fastrpc_test -a v68 exited with non-zero status"
    fi
    echo "[INFO] Test log saved to: $TEST_LOG"
else
    echo ""
    echo "[FAIL] fastrpc-test not found in current apt sources"
    echo ""
    echo "Possible reasons:"
    echo "  - Current system is not Dragon Q6A official R2+ RadxaOS"
    echo "  - Radxa apt source is not configured"
    echo "  - Package name may differ in your OS version"
    echo ""
    echo "Please verify:"
    echo "  1. cat /etc/os-release (should show RadxaOS / Noble)"
    echo "  2. grep -R radxa /etc/apt/sources.list.d/ (should show Radxa repo)"
    echo "  3. apt-cache search fastrpc (check available packages)"
    echo ""

    # Still run diag
    echo "[INFO] Running NPU diagnostic for analysis..."
    bash ~/q6a_vision_setup/scripts/q6a_npu_diag.sh 2>&1 | tail -20
fi

echo ""
echo "=========================================="
echo " FastRPC Enable Complete"
echo "=========================================="
