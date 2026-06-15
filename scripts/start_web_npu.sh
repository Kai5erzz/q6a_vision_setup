#!/usr/bin/env bash
# Start Q6A NPU YOLO Web Debug Panel
# Uses venv_qai238 + QAIRT SDK environment

set -uo pipefail

echo "=========================================="
echo " Starting Q6A NPU YOLO Web Panel"
echo "=========================================="

# Activate NPU venv
source ~/q6a_vision_setup/npu/venv_qai238/bin/activate || {
    echo "[ERROR] Cannot activate venv_qai238"
    exit 1
}

# Load QAIRT environment
source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh || {
    echo "[ERROR] Cannot load QAIRT environment"
    exit 1
}

echo ""
echo "Starting web panel..."
echo "  URL: http://0.0.0.0:8082/"
echo "  Press Ctrl+C to stop"
echo ""

exec python3 ~/q6a_vision_setup/vision_app/web_debug_panel_npu.py \
    --host 0.0.0.0 \
    --port 8082 \
    --low-latency \
    --person-only \
    "$@"
