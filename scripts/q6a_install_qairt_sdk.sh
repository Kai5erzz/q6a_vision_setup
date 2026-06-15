#!/usr/bin/env bash
# Q6A Install QAIRT SDK
# Downloads and extracts the Qualcomm AI Runtime SDK.
# Output: ~/q6a_vision_setup/logs/qairt_sdk_install.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qairt_sdk_install.txt
DL_DIR=~/q6a_vision_setup/npu/downloads
INSTALL_DIR=~/q6a_vision_setup/npu/qairt
QAIRT_VERSION=2.42.0.251225
ZIP_FILE="$DL_DIR/v${QAIRT_VERSION}.zip"
mkdir -p "$DL_DIR" "$INSTALL_DIR" "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A Install QAIRT SDK"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo " QAIRT_VERSION=$QAIRT_VERSION"
echo "=========================================="
echo ""

# Step 1: Check if already extracted
SDK_CANDIDATE="$INSTALL_DIR/qairt/$QAIRT_VERSION"
if [ -d "$SDK_CANDIDATE" ] && [ -f "$SDK_CANDIDATE/bin/envsetup.sh" ]; then
    echo "[OK] QAIRT SDK already extracted at: $SDK_CANDIDATE"
    echo "[INFO] Skipping download and extraction."
    echo ""
    echo "--- Checking key files ---"
    for f in bin/envsetup.sh bin/check-linux-dependency.sh bin/envcheck; do
        [ -f "$SDK_CANDIDATE/$f" ] && echo "[OK] $f" || echo "[MISS] $f"
    done
    for f in lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so lib/aarch64-oe-linux-gcc11.2/libQnnSystem.so lib/aarch64-oe-linux-gcc11.2/libQnnCpu.so; do
        [ -f "$SDK_CANDIDATE/$f" ] && echo "[OK] $f" || echo "[MISS] $f"
    done
    echo ""
    echo "=========================================="
    echo "[RESULT] SDK already installed"
    echo "=========================================="
    exit 0
fi

# Step 2: Check if zip exists
if [ ! -f "$ZIP_FILE" ]; then
    echo "[INFO] Zip not found: $ZIP_FILE"
    echo "[INFO] Attempting download from Qualcomm Software Center..."
    echo ""

    DOWNLOAD_URL="https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/${QAIRT_VERSION}/v${QAIRT_VERSION}.zip"

    if wget -q --show-progress -O "$ZIP_FILE" "$DOWNLOAD_URL" 2>&1; then
        echo "[OK] Downloaded: $ZIP_FILE"
        ls -lh "$ZIP_FILE"
    else
        echo ""
        echo "[FAIL] Download failed."
        echo ""
        echo "Possible reasons:"
        echo "  - Qualcomm Software Center requires login"
        echo "  - URL may have changed"
        echo "  - Network connectivity issue"
        echo ""
        echo "Manual download instructions:"
        echo "  1. Visit: https://softwarecenter.qualcomm.com/"
        echo "  2. Search for 'Qualcomm AI Runtime Community'"
        echo "  3. Download version $QAIRT_VERSION"
        echo "  4. Place the zip file at:"
        echo "     $ZIP_FILE"
        echo "  5. Re-run this script"
        echo ""
        echo "[RESULT] STOPPED - download failed, user must manually download"
        exit 1
    fi
else
    echo "[OK] Zip file exists: $ZIP_FILE"
    ls -lh "$ZIP_FILE"
fi
echo ""

# Step 3: Extract SDK
echo "[STEP 3] Extracting SDK to $INSTALL_DIR"
cd "$INSTALL_DIR" || exit 1

if unzip -o "$ZIP_FILE" 2>&1 | tail -5; then
    echo "[OK] Extraction complete"
else
    echo "[FAIL] Extraction failed"
    echo "[RESULT] STOPPED - unzip failed"
    exit 1
fi
echo ""

# Step 4: Find SDK root
echo "[STEP 4] Locating SDK root"
SDK_ROOT=""

# Try expected path first
if [ -d "$INSTALL_DIR/qairt/$QAIRT_VERSION" ] && [ -f "$INSTALL_DIR/qairt/$QAIRT_VERSION/bin/envsetup.sh" ]; then
    SDK_ROOT="$INSTALL_DIR/qairt/$QAIRT_VERSION"
else
    # Search for envsetup.sh
    FOUND=$(find "$INSTALL_DIR" -maxdepth 5 -name "envsetup.sh" -path "*/bin/envsetup.sh" 2>/dev/null | head -1)
    if [ -n "$FOUND" ]; then
        SDK_ROOT="$(dirname "$(dirname "$FOUND")")"
    fi
fi

if [ -z "$SDK_ROOT" ]; then
    echo "[FAIL] Cannot locate QAIRT SDK root directory"
    echo "[INFO] Searched for: bin/envsetup.sh under $INSTALL_DIR"
    echo ""
    echo "--- Directory listing ---"
    find "$INSTALL_DIR" -maxdepth 3 -type d | head -30
    echo "[RESULT] STOPPED - SDK root not found"
    exit 1
fi

echo "[OK] SDK root: $SDK_ROOT"
echo ""

# Step 5: Verify key files
echo "[STEP 5] Verifying key files"
MISSING=0
for f in bin/envsetup.sh bin/check-linux-dependency.sh bin/envcheck; do
    if [ -f "$SDK_ROOT/$f" ]; then
        echo "[OK] $f"
    else
        echo "[MISS] $f"
        ((MISSING++))
    fi
done

# Search for libraries (path may vary)
echo ""
echo "--- Searching for QNN libraries ---"
for lib in libQnnHtp.so libQnnSystem.so libQnnCpu.so; do
    FOUND=$(find "$SDK_ROOT" -name "$lib" 2>/dev/null | head -1)
    if [ -n "$FOUND" ]; then
        echo "[OK] $lib → $FOUND"
    else
        echo "[MISS] $lib"
        ((MISSING++))
    fi
done

echo ""
echo "--- Searching for hexagon libraries ---"
HEX_DIR=$(find "$SDK_ROOT" -type d -name "hexagon-v68" 2>/dev/null | head -1)
if [ -n "$HEX_DIR" ]; then
    echo "[OK] hexagon-v68 → $HEX_DIR"
    if [ -d "$HEX_DIR/unsigned" ]; then
        echo "[OK] hexagon-v68/unsigned exists"
        ls "$HEX_DIR/unsigned/" | head -10
    else
        echo "[MISS] hexagon-v68/unsigned"
        ((MISSING++))
    fi
else
    echo "[MISS] hexagon-v68 directory"
    ((MISSING++))
fi

echo ""
if [ "$MISSING" -gt 0 ]; then
    echo "[WARNING] $MISSING key files missing"
else
    echo "[OK] All key files found"
fi

echo ""
echo "=========================================="
echo "[RESULT] QAIRT SDK Installation Complete"
echo "  SDK Root: $SDK_ROOT"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
