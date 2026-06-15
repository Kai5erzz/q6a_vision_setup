#!/usr/bin/env bash
# Q6A QAIRT SDK Environment Variables
# Source this script: source ~/q6a_vision_setup/scripts/q6a_qairt_env.sh

QAIRT_VERSION="2.42.0.251225"
INSTALL_DIR="$HOME/q6a_vision_setup/npu/qairt"

# Auto-locate QAIRT SDK root
QAIRT_SDK_ROOT=""

# Try expected path
CANDIDATE="$INSTALL_DIR/qairt/$QAIRT_VERSION"
if [ -d "$CANDIDATE" ] && [ -f "$CANDIDATE/bin/envsetup.sh" ]; then
    QAIRT_SDK_ROOT="$CANDIDATE"
else
    # Search for envsetup.sh
    FOUND=$(find "$INSTALL_DIR" -maxdepth 5 -name "envsetup.sh" -path "*/bin/envsetup.sh" 2>/dev/null | head -1)
    if [ -n "$FOUND" ]; then
        QAIRT_SDK_ROOT="$(dirname "$(dirname "$FOUND")")"
    fi
fi

if [ -z "$QAIRT_SDK_ROOT" ]; then
    echo "[ERROR] Cannot locate QAIRT SDK root directory"
    echo "[ERROR] Expected: $INSTALL_DIR/qairt/$QAIRT_VERSION"
    echo "[ERROR] Run q6a_install_qairt_sdk.sh first"
    return 1 2>/dev/null || exit 1
fi

# Core environment
export PRODUCT_SOC=6490
export DSP_ARCH=68
export QAIRT_VERSION="$QAIRT_VERSION"
export QAIRT_SDK_ROOT="$QAIRT_SDK_ROOT"
export QNN_SDK_ROOT="$QAIRT_SDK_ROOT"

# Source official envsetup if available
if [ -f "$QAIRT_SDK_ROOT/bin/envsetup.sh" ]; then
    source "$QAIRT_SDK_ROOT/bin/envsetup.sh" 2>/dev/null
fi

# Library paths
LIB_DIR=""
# Find the aarch64 lib directory
for candidate in "$QAIRT_SDK_ROOT/lib/aarch64-oe-linux-gcc11.2" \
                 "$QAIRT_SDK_ROOT/lib/aarch64-oe-linux-gcc8.2" \
                 "$QAIRT_SDK_ROOT/lib/aarch64-android" \
                 "$QAIRT_SDK_ROOT/lib/aarch64-linux"; do
    if [ -d "$candidate" ]; then
        LIB_DIR="$candidate"
        break
    fi
done

if [ -n "$LIB_DIR" ]; then
    export LD_LIBRARY_PATH="$LIB_DIR:${LD_LIBRARY_PATH:-}"
fi

# Hexagon DSP libraries
HEX_DIR=""
for candidate in "$QAIRT_SDK_ROOT/lib/hexagon-v${DSP_ARCH}/unsigned" \
                 "$QAIRT_SDK_ROOT/lib/hexagon-v68/unsigned"; do
    if [ -d "$candidate" ]; then
        HEX_DIR="$candidate"
        break
    fi
done

export ADSP_LIBRARY_PATH="${HEX_DIR:+$HEX_DIR:}/usr/lib/dsp/cdsp:/usr/lib/dsp/adsp:/usr/lib/aarch64-linux-gnu"

# Print environment
echo "[QAIRT ENV] PRODUCT_SOC=$PRODUCT_SOC"
echo "[QAIRT ENV] DSP_ARCH=$DSP_ARCH"
echo "[QAIRT ENV] QAIRT_VERSION=$QAIRT_VERSION"
echo "[QAIRT ENV] QAIRT_SDK_ROOT=$QAIRT_SDK_ROOT"
echo "[QAIRT ENV] QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "[QAIRT ENV] ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
echo "[QAIRT ENV] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
