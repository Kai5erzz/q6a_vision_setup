#!/usr/bin/env bash
# Q6A Check QAIRT SDK Dependencies
# Output: ~/q6a_vision_setup/logs/qairt_sdk_check.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qairt_sdk_check.txt
VENV=~/q6a_vision_setup/venv/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qairt_env.sh
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A QAIRT SDK Dependency Check"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Load environment
echo "[STEP 1] Loading QAIRT environment"
if [ -f "$QAIRT_ENV" ]; then
    source "$QAIRT_ENV" 2>&1
else
    echo "[FAIL] QAIRT env script not found: $QAIRT_ENV"
    exit 1
fi
echo ""

if [ -z "${QAIRT_SDK_ROOT:-}" ]; then
    echo "[FAIL] QAIRT_SDK_ROOT not set"
    exit 1
fi
echo ""

# Step 2: check-linux-dependency.sh
echo "[STEP 2] Running check-linux-dependency.sh"
CHECK_SCRIPT="$QAIRT_SDK_ROOT/bin/check-linux-dependency.sh"
if [ -f "$CHECK_SCRIPT" ]; then
    if sudo "$CHECK_SCRIPT" 2>&1; then
        echo "[OK] check-linux-dependency.sh passed"
    else
        echo "[WARNING] check-linux-dependency.sh had issues (non-fatal)"
    fi
else
    echo "[SKIP] check-linux-dependency.sh not found at: $CHECK_SCRIPT"
fi
echo ""

# Step 3: envcheck
echo "[STEP 3] Running envcheck -c"
ENVCHECK="$QAIRT_SDK_ROOT/bin/envcheck"
if [ -f "$ENVCHECK" ]; then
    if "$ENVCHECK" -c 2>&1; then
        echo "[OK] envcheck -c passed"
    else
        echo "[WARNING] envcheck -c had issues (non-fatal)"
    fi
else
    echo "[SKIP] envcheck not found at: $ENVCHECK"
fi
echo ""

# Step 4: check-python-dependency
echo "[STEP 4] Running check-python-dependency"
PY_CHECK="$QAIRT_SDK_ROOT/bin/check-python-dependency"
if [ -f "$PY_CHECK" ]; then
    echo "--- System Python ---"
    python3 --version 2>&1
    echo "--- Running check ---"
    if python3 "$PY_CHECK" 2>&1; then
        echo "[OK] check-python-dependency passed"
    else
        echo "[WARNING] check-python-dependency had issues"
        echo ""
        echo "NOTE: Official docs suggest Python 3.10."
        echo "Current venv Python is 3.12."
        echo "Do NOT downgrade system Python."
        echo "If needed later, create a separate Python 3.10 venv."
    fi
else
    echo "[SKIP] check-python-dependency not found at: $PY_CHECK"
fi
echo ""

# Step 5: Verify key libraries
echo "[STEP 5] Verifying key QNN libraries"
for lib in libQnnHtp.so libQnnSystem.so libQnnCpu.so; do
    FOUND=$(find "$QAIRT_SDK_ROOT" -name "$lib" 2>/dev/null | head -1)
    if [ -n "$FOUND" ]; then
        echo "[OK] $lib → $FOUND"
    else
        echo "[MISS] $lib"
    fi
done
echo ""

# Step 6: Verify hexagon libraries
echo "[STEP 6] Verifying hexagon libraries"
HEX_DIR=$(find "$QAIRT_SDK_ROOT" -type d -name "hexagon-v68" 2>/dev/null | head -1)
if [ -n "$HEX_DIR" ]; then
    echo "[OK] hexagon-v68 → $HEX_DIR"
    if [ -d "$HEX_DIR/unsigned" ]; then
        echo "[OK] hexagon-v68/unsigned:"
        ls "$HEX_DIR/unsigned/" 2>/dev/null | head -10
    fi
else
    echo "[MISS] hexagon-v68"
fi
echo ""

echo "=========================================="
echo " QAIRT SDK Dependency Check Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
