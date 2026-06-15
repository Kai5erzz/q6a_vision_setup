#!/usr/bin/env bash
# QAI 2.38 ADSP_LIBRARY_PATH A/B/C Comparison Test
# Output: ~/q6a_vision_setup/logs/qai238_adsp_path_ab_test.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/qai238_adsp_path_ab_test.txt
VENV=~/q6a_vision_setup/npu/venv_qai238/bin/activate
QAIRT_ENV=~/q6a_vision_setup/scripts/q6a_qai238_env.sh
SAMPLES_DIR=~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " QAI 2.38 ADSP_LIBRARY_PATH A/B/C Test"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# Activate
source "$VENV" 2>/dev/null || { echo "[FAIL] Cannot activate venv"; exit 1; }
source "$QAIRT_ENV" 2>&1
echo ""

cd "$SAMPLES_DIR" || { echo "[FAIL] Cannot cd to $SAMPLES_DIR"; exit 1; }

HEX_PATH="$QNN_SDK_ROOT/lib/hexagon-v68/unsigned"
USRP_CDSP="/usr/lib/dsp/cdsp"
USRP_ADSP="/usr/lib/dsp/adsp"

# Define paths A, B, C
PATH_A="$HEX_PATH"
PATH_B="$HEX_PATH:$USRP_CDSP:$USRP_ADSP"
PATH_C="$USRP_CDSP:$USRP_ADSP:$HEX_PATH"

# Find a demo to test
DEMO=""
for d in shufflenet_v2 squeezenet1_1 efficientnet_b0; do
    if [ -d "$d" ] && [ -f "$d/${d}.py" ]; then
        DEMO="$d"
        break
    fi
done

if [ -z "$DEMO" ]; then
    echo "[FAIL] No lightweight demo found"
    exit 1
fi

echo "Using demo: $DEMO"
echo ""

run_test() {
    local label="$1"
    local adsp_path="$2"
    echo "=========================================="
    echo " Test $label: ADSP_LIBRARY_PATH=$adsp_path"
    echo "=========================================="
    export ADSP_LIBRARY_PATH="$adsp_path"
    echo "  ADSP_LIBRARY_PATH=$ADSP_LIBRARY_PATH"

    START_T=$(date +%s%N)
    OUTPUT=$(python3 "$DEMO/${DEMO}.py" 2>&1)
    RET=$?
    END_T=$(date +%s%N)
    ELAPSED=$(( (END_T - START_T) / 1000000 ))

    echo "  Exit code: $RET"
    echo "  Time: ${ELAPSED}ms"

    # Check for key errors
    if echo "$OUTPUT" | grep -q "DspTransport.openSession qnn_open failed"; then
        echo "  DSP Transport: FAIL (qnn_open failed)"
    else
        echo "  DSP Transport: OK"
    fi

    if echo "$OUTPUT" | grep -q "Failed to load skel"; then
        echo "  Skel Load: FAIL"
    else
        echo "  Skel Load: OK"
    fi

    if echo "$OUTPUT" | grep -q "TypeError"; then
        echo "  TypeError: YES"
    else
        echo "  TypeError: NO"
    fi

    if [ $RET -eq 0 ]; then
        echo "  Result: PASS"
    else
        echo "  Result: FAIL"
    fi

    # Save output
    echo "$OUTPUT" > "/tmp/qai238_test_${label}.log"
    echo ""
}

# Run tests
run_test "A" "$PATH_A"
run_test "B" "$PATH_B"
run_test "C" "$PATH_C"

# Summary
echo "=========================================="
echo " ADSP_LIBRARY_PATH A/B/C Summary"
echo "=========================================="
echo "A (hexagon only):           $(cat /tmp/qai238_test_A.log | grep -c 'PASS' || echo 0) pass indicators"
echo "B (hexagon+usr/dsp):        $(cat /tmp/qai238_test_B.log | grep -c 'PASS' || echo 0) pass indicators"
echo "C (usr/dsp first+hexagon):  $(cat /tmp/qai238_test_C.log | grep -c 'PASS' || echo 0) pass indicators"
echo ""
echo "See /tmp/qai238_test_{A,B,C}.log for full outputs"

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
