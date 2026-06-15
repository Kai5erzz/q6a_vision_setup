#!/usr/bin/env bash
# QAI 2.38 API Inspection Script
# Compares qai_appbuilder API with yolov8_det demo expectations
# Output: ~/q6a_vision_setup/logs/qai238_api_inspect.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai238_api_inspect.txt
VENV=~/q6a_vision_setup/npu/venv_qai238/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qai238_env.sh
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
YOLO_SCRIPT="$SAMPLES_DIR/yolov8_det/yolov8_det.py"
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " QAI 2.38 API Inspection"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Activate
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
source "$QAIRT_ENV" 2>&1
echo ""

# Step 1: Introspect qai_appbuilder
echo "=========================================="
echo "[STEP 1] qai_appbuilder API"
echo "=========================================="
python3 - <<'PY'
import sys
import inspect

try:
    import qai_appbuilder
    print("qai_appbuilder import: OK")
    print()

    # List all public attributes
    attrs = [a for a in dir(qai_appbuilder) if not a.startswith('_')]
    print("Public attributes:")
    for a in attrs:
        obj = getattr(qai_appbuilder, a)
        print(f"  {a}: {type(obj).__name__}")
    print()

    # Inspect QNNContext if it exists
    if hasattr(qai_appbuilder, 'QNNContext'):
        cls = qai_appbuilder.QNNContext
        print("--- QNNContext ---")
        print(f"  type: {type(cls)}")
        methods = [m for m in dir(cls) if not m.startswith('_')]
        print(f"  methods: {methods}")
        for m in methods:
            method = getattr(cls, m)
            if callable(method):
                try:
                    sig = inspect.signature(method)
                    print(f"    {m}{sig}")
                except:
                    print(f"    {m}: (no signature)")
        print()

    # Check for Inference method
    print("--- Looking for Inference ---")
    for a in attrs:
        obj = getattr(qai_appbuilder, a)
        if hasattr(obj, 'Inference'):
            print(f"  {a}.Inference exists")
            try:
                sig = inspect.signature(obj.Inference)
                print(f"    signature: {sig}")
            except:
                pass
    print()

except Exception as e:
    print("qai_appbuilder import: FAILED")
    print("error:", repr(e))
PY

# Step 2: Extract Inference calls from yolov8_det.py
echo ""
echo "=========================================="
echo "[STEP 2] yolov8_det.py Inference calls"
echo "=========================================="
if [ -f "$YOLO_SCRIPT" ]; then
    echo "--- grep 'Inference' ---"
    grep -n "Inference" "$YOLO_SCRIPT" 2>/dev/null || echo "  (no Inference calls found)"
    echo ""
    echo "--- grep 'context' ---"
    grep -n "context\|Context" "$YOLO_SCRIPT" 2>/dev/null | head -20 || echo "  (no context calls found)"
    echo ""
    echo "--- grep 'model_initialize\|model_inference' ---"
    grep -n "model_initialize\|model_inference\|model_load\|load_model" "$YOLO_SCRIPT" 2>/dev/null | head -20 || echo "  (no model calls found)"
else
    echo "[WARNING] yolov8_det.py not found at: $YOLO_SCRIPT"
fi
echo ""

echo "=========================================="
echo " API Inspection Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
