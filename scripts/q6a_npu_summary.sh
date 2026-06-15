#!/usr/bin/env bash
# Q6A NPU Status Summary (with QAIRT SDK)
# Output: ~/q6a_vision_setup/logs/q6a_npu_summary.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/q6a_npu_summary.txt
VENV=~/q6a_vision_setup/venv/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qairt_env.sh
NPU_ENV=~/q6a_vision_setup/scripts/q6a_npu_env.sh
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A NPU Status Summary"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

PASS=0
FAIL=0
WARN=0

check() {
    local desc="$1"
    local result="$2"
    if [ "$result" = "PASS" ]; then
        echo "[PASS] $desc"
        ((PASS++))
    elif [ "$result" = "WARN" ]; then
        echo "[WARN] $desc"
        ((WARN++))
    else
        echo "[FAIL] $desc"
        ((FAIL++))
    fi
}

# 1. FastRPC nodes
echo "=== 1. FastRPC Device Nodes ==="
for dev in /dev/fastrpc-adsp /dev/fastrpc-cdsp /dev/fastrpc-cdsp-secure; do
    if [ -e "$dev" ]; then
        check "$dev exists" "PASS"
    else
        check "$dev exists" "FAIL"
    fi
done
echo ""

# 2. /usr/lib/dsp
echo "=== 2. DSP Libraries ==="
if [ -d /usr/lib/dsp ]; then
    check "/usr/lib/dsp exists" "PASS"
else
    check "/usr/lib/dsp exists" "FAIL"
fi
echo ""

# 3. ResNet50 QAIRT
echo "=== 3. ResNet50 QAIRT ==="
RESNET_LOG=~/q6a_vision_setup/logs/resnet50_qairt_test.txt
if [ -f "$RESNET_LOG" ] && grep -qi "PASSED\|PASS" "$RESNET_LOG" 2>/dev/null; then
    check "ResNet50 QAIRT quick example" "PASS"
else
    check "ResNet50 QAIRT quick example" "FAIL"
fi
echo ""

# 4. QAIRT SDK
echo "=== 4. QAIRT SDK ==="
QAIRT_SDK_ROOT=""
if [ -f "$QAIRT_ENV" ]; then
    # Source silently
    QAIRT_VERSION_TMP="2.42.0.251225"
    CANDIDATE="$HOME/q6a_vision_setup/npu/qairt/qairt/$QAIRT_VERSION_TMP"
    if [ -d "$CANDIDATE" ] && [ -f "$CANDIDATE/bin/envsetup.sh" ]; then
        QAIRT_SDK_ROOT="$CANDIDATE"
    else
        FOUND=$(find "$HOME/q6a_vision_setup/npu/qairt" -maxdepth 5 -name "envsetup.sh" -path "*/bin/envsetup.sh" 2>/dev/null | head -1)
        [ -n "$FOUND" ] && QAIRT_SDK_ROOT="$(dirname "$(dirname "$FOUND")")"
    fi
fi

if [ -n "$QAIRT_SDK_ROOT" ] && [ -d "$QAIRT_SDK_ROOT" ]; then
    check "QAIRT SDK installed" "PASS"
    echo "  Path: $QAIRT_SDK_ROOT"

    # Check version
    if echo "$QAIRT_SDK_ROOT" | grep -q "2.42.0.251225"; then
        check "QAIRT_VERSION=2.42.0.251225" "PASS"
    else
        check "QAIRT_VERSION=2.42.0.251225" "WARN"
        echo "  Actual path: $QAIRT_SDK_ROOT"
    fi

    # Check key files
    for f in bin/envsetup.sh; do
        [ -f "$QAIRT_SDK_ROOT/$f" ] && check "$f" "PASS" || check "$f" "FAIL"
    done

    # Check libraries
    for lib in libQnnHtp.so libQnnSystem.so libQnnCpu.so; do
        if find "$QAIRT_SDK_ROOT" -name "$lib" 2>/dev/null | grep -q .; then
            check "$lib" "PASS"
        else
            check "$lib" "FAIL"
        fi
    done

    # Check hexagon
    if find "$QAIRT_SDK_ROOT" -type d -name "hexagon-v68" 2>/dev/null | grep -q .; then
        check "hexagon-v68" "PASS"
        HEX_DIR=$(find "$QAIRT_SDK_ROOT" -type d -name "hexagon-v68" 2>/dev/null | head -1)
        [ -d "$HEX_DIR/unsigned" ] && check "hexagon-v68/unsigned" "PASS" || check "hexagon-v68/unsigned" "FAIL"
    else
        check "hexagon-v68" "FAIL"
    fi
else
    check "QAIRT SDK installed" "FAIL"
fi
echo ""

# 5. qai_appbuilder import
echo "=== 5. QAI AppBuilder ==="
source "$VENV" 2>/dev/null
[ -f "$NPU_ENV" ] && source "$NPU_ENV" 2>/dev/null

IMPORT_RESULT=$(python3 -c "
try:
    import qai_appbuilder
    print('OK')
except Exception as e:
    print('FAIL:' + repr(e))
" 2>&1)

if [ "$IMPORT_RESULT" = "OK" ]; then
    check "qai_appbuilder import" "PASS"
else
    check "qai_appbuilder import" "FAIL"
fi
echo ""

# 6. QAI AppBuilder demo (with QAIRT)
echo "=== 6. QAI AppBuilder Demo (with QAIRT) ==="
DEMO_LOG=~/q6a_vision_setup/logs/qai_demos_with_qairt.txt
if [ -f "$DEMO_LOG" ]; then
    if grep -qi "completed successfully" "$DEMO_LOG" 2>/dev/null; then
        check "QAI AppBuilder demo" "PASS"
    else
        check "QAI AppBuilder demo" "FAIL"
    fi
else
    check "QAI AppBuilder demo" "FAIL"
    echo "  (log not found: $DEMO_LOG)"
fi
echo ""

# 7. yolov8_det NPU demo
echo "=== 7. YOLOv8 NPU Demo ==="
if [ -f "$DEMO_LOG" ] && grep -qi "yolov8_det completed successfully" "$DEMO_LOG" 2>/dev/null; then
    check "yolov8_det NPU demo" "PASS"
else
    check "yolov8_det NPU demo" "FAIL"
fi
echo ""

# 8. QAI 2.38 venv
echo "=== 8. QAI 2.38 Environment ==="
QAI238_VENV=~/q6a_vision_setup/npu/venv_qai238
if [ -d "$QAI238_VENV" ]; then
    check "venv_qai238 exists" "PASS"
    QAI238_IMPORT=$(source "$QAI238_VENV/bin/activate" 2>/dev/null && python3 -c "
try:
    import qai_appbuilder
    import importlib.metadata as md
    print(md.version('qai_appbuilder'))
except Exception as e:
    print('FAIL:' + repr(e))
" 2>&1)
    if [ "$QAI238_IMPORT" = "2.38.0" ]; then
        check "qai_appbuilder 2.38.0 import" "PASS"
    elif echo "$QAI238_IMPORT" | grep -q "FAIL"; then
        check "qai_appbuilder 2.38.0 import" "FAIL"
        echo "  $QAI238_IMPORT"
    else
        check "qai_appbuilder 2.38.0 import" "WARN"
        echo "  version: $QAI238_IMPORT"
    fi
else
    check "venv_qai238 exists" "FAIL"
    QAI238_IMPORT="FAIL"
fi
echo ""

# 9. QAI 2.38 light demo
echo "=== 9. QAI 2.38 Light Demo ==="
LIGHT_LOG=~/q6a_vision_setup/logs/qai238_light_demo.txt
if [ -f "$LIGHT_LOG" ] && grep -qi "PASS.*completed" "$LIGHT_LOG" 2>/dev/null; then
    check "QAI 2.38 light demo" "PASS"
else
    check "QAI 2.38 light demo" "FAIL"
fi
echo ""

# 10. QAI 2.38 yolov8_det
echo "=== 10. QAI 2.38 YOLOv8 Detection ==="
YOLO_LOG=~/q6a_vision_setup/logs/qai238_yolov8_det.txt
if [ -f "$YOLO_LOG" ] && grep -qi "PASS.*yolov8_det completed" "$YOLO_LOG" 2>/dev/null; then
    check "QAI 2.38 yolov8_det" "PASS"
    # Extract inference time
    INFER_T=$(grep -oP "model_inference.*?(\d+\.?\d*)\s*ms" "$YOLO_LOG" 2>/dev/null | tail -1)
    [ -n "$INFER_T" ] && echo "  Inference: $INFER_T"
else
    check "QAI 2.38 yolov8_det" "FAIL"
fi
echo ""

# 11. ADSP path test results
echo "=== 11. ADSP Path A/B/C Test ==="
ADSP_LOG=~/q6a_vision_setup/logs/qai238_adsp_path_ab_test.txt
if [ -f "$ADSP_LOG" ]; then
    for label in A B C; do
        RESULT=$(grep -A2 "Test $label" "$ADSP_LOG" 2>/dev/null | grep "Result:" | head -1)
        if [ -n "$RESULT" ]; then
            echo "  $label: $RESULT"
        fi
    done
else
    echo "  (not run yet)"
fi
echo ""

# 12. Integration readiness
echo "=== 12. Web Debug Panel NPU Integration Readiness ==="
READY=true
[ ! -e /dev/fastrpc-cdsp ] && READY=false
[ "$QAI238_IMPORT" = "FAIL" ] && READY=false
[ -z "$QAIRT_SDK_ROOT" ] && READY=false

# Check if light demo or yolov8 passed
LIGHT_PASS=false
YOLO_PASS=false
[ -f "$LIGHT_LOG" ] && grep -qi "PASS.*completed" "$LIGHT_LOG" 2>/dev/null && LIGHT_PASS=true
[ -f "$YOLO_LOG" ] && grep -qi "PASS.*yolov8_det completed" "$YOLO_LOG" 2>/dev/null && YOLO_PASS=true

if [ "$READY" = true ] && ([ "$LIGHT_PASS" = true ] || [ "$YOLO_PASS" = true ]); then
    check "Ready for Web Debug Panel NPU YOLO integration" "PASS"
else
    check "Ready for Web Debug Panel NPU YOLO integration" "FAIL"
    echo "  Light demo: $LIGHT_PASS, YOLOv8: $YOLO_PASS"
fi
echo ""

echo "=========================================="
echo " Summary: PASS=$PASS  FAIL=$FAIL  WARN=$WARN"
echo "=========================================="
echo ""
echo "Log files:"
echo "  NPU diag:         ~/q6a_vision_setup/logs/q6a_npu_diag.txt"
echo "  ResNet50 QAIRT:   ~/q6a_vision_setup/logs/resnet50_qairt_test.txt"
echo "  QAIRT SDK:        ~/q6a_vision_setup/logs/qairt_sdk_install.txt"
echo "  QAIRT check:      ~/q6a_vision_setup/logs/qairt_sdk_check.txt"
echo "  QAI 2.38 env:     ~/q6a_vision_setup/logs/qai238_env_create.txt"
echo "  QAI 2.38 prep:    ~/q6a_vision_setup/logs/qai238_prepare_samples.txt"
echo "  QAI 2.38 test:    ~/q6a_vision_setup/logs/qai238_minimal_test.txt"
echo "  QAI 2.38 light:   ~/q6a_vision_setup/logs/qai238_light_demo.txt"
echo "  QAI 2.38 yolov8:  ~/q6a_vision_setup/logs/qai238_yolov8_det.txt"
echo "  ADSP A/B/C:       ~/q6a_vision_setup/logs/qai238_adsp_path_ab_test.txt"
echo "  API inspect:      ~/q6a_vision_setup/logs/qai238_api_inspect.txt"
echo "  This summary:     $LOG"

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
