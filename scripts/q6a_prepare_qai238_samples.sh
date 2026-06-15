#!/usr/bin/env bash
# Prepare QAI 2.38 samples with correct qai_libs symlinks
# Output: ~/q6a_vision_setup/logs/qai238_prepare_samples.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai238_prepare_samples.txt
REPO_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qai238_env.sh
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Prepare QAI 2.38 Samples"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Step 1: Load environment
echo "[STEP 1] Loading QAI 2.38 environment"
source "$QAIRT_ENV" 2>&1
echo ""

# Step 2: Check repo
echo "[STEP 2] Checking ai-engine-direct-helper repo"
cd "$REPO_DIR" || { echo "[FAIL] Repo not found: $REPO_DIR"; exit 1; }

echo "--- git status ---"
git status 2>&1 | head -10
echo "--- branch ---"
BRANCH=$(git branch --show-current 2>&1)
echo "Current branch: $BRANCH"
echo "--- commit ---"
git rev-parse HEAD 2>&1
echo ""

if [ "$BRANCH" != "radxa-dev" ]; then
    echo "[INFO] Not on radxa-dev branch, switching..."
    git fetch origin 2>&1
    git checkout radxa-dev 2>&1
    git pull 2>&1
    echo "[OK] Now on: $(git branch --show-current)"
fi
echo ""

# Step 3: Create qai_libs symlinks
echo "[STEP 3] Creating qai_libs symlinks"
LIB_DIR="$QNN_SDK_ROOT/lib/aarch64-oe-linux-gcc11.2"

if [ ! -d "$LIB_DIR" ]; then
    echo "[FAIL] Library directory not found: $LIB_DIR"
    echo "[INFO] Searching for alternatives..."
    find "$QNN_SDK_ROOT/lib" -maxdepth 1 -type d -name "aarch64*" 2>/dev/null
    exit 1
fi

# samples/linux/python
SAMP1="$REPO_DIR/samples/linux/python"
if [ -d "$SAMP1" ]; then
    ln -sfn "$LIB_DIR" "$SAMP1/qai_libs"
    echo "[OK] $SAMP1/qai_libs -> $LIB_DIR"
else
    echo "[FAIL] $SAMP1 does not exist"
fi

# samples/python
SAMP2="$REPO_DIR/samples/python"
mkdir -p "$SAMP2"
ln -sfn "$LIB_DIR" "$SAMP2/qai_libs"
echo "[OK] $SAMP2/qai_libs -> $LIB_DIR"
echo ""

# Step 4: Verify symlinks
echo "[STEP 4] Verifying symlinks"
echo "--- samples/linux/python/qai_libs ---"
ls -l "$SAMP1/qai_libs" 2>/dev/null || echo "  (not found)"
echo "--- samples/linux/python/qai_libs/libQnnHtp.so ---"
ls -l "$SAMP1/qai_libs/libQnnHtp.so" 2>/dev/null || echo "  (not found)"
echo ""

echo "--- hexagon libraries ---"
ls -l "$QNN_SDK_ROOT/lib/hexagon-v68/unsigned/libQnnHtpV68Skel.so" 2>/dev/null || echo "  libQnnHtpV68Skel.so: not found"
ls -l "$QNN_SDK_ROOT/lib/hexagon-v68/unsigned/libQnnHtpV68.so" 2>/dev/null || echo "  libQnnHtpV68.so: not found"
ls -l "$QNN_SDK_ROOT/lib/hexagon-v68/unsigned/libQnnSystem.so" 2>/dev/null || echo "  libQnnSystem.so: not found"
echo ""

echo "=========================================="
echo "[RESULT] Sample Preparation Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
