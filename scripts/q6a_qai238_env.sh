#!/usr/bin/env bash
# QAI 2.38 Environment Variables
# Source this script: source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh

export PRODUCT_SOC=6490
export DSP_ARCH=68
export QAIRT_VERSION=2.42.0.251225
export QAIRT_SDK_ROOT=/home/radxa/q6a_vision_setup/npu/qairt/qairt/2.42.0.251225
export QNN_SDK_ROOT=$QAIRT_SDK_ROOT

# Source official envsetup
if [ -f "$QAIRT_SDK_ROOT/bin/envsetup.sh" ]; then
    source "$QAIRT_SDK_ROOT/bin/envsetup.sh" 2>/dev/null
fi

# Set library paths (strict Radxa doc: only hexagon-v68/unsigned)
export LD_LIBRARY_PATH=$QNN_SDK_ROOT/lib/aarch64-oe-linux-gcc11.2:${LD_LIBRARY_PATH:-}
export ADSP_LIBRARY_PATH=$QNN_SDK_ROOT/lib/hexagon-v${DSP_ARCH}/unsigned

echo "[QAI238 ENV] PRODUCT_SOC=$PRODUCT_SOC"
echo "[QAI238 ENV] DSP_ARCH=$DSP_ARCH"
echo "[QAI238 ENV] QAIRT_SDK_ROOT=$QAIRT_SDK_ROOT"
echo "[QAI238 ENV] QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "[QAI238 ENV] ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"
echo "[QAI238 ENV] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
