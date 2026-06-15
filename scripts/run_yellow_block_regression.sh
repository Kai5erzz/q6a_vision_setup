#!/bin/bash
# Yellow Block Regression Test
# Generates synthetic test images and runs YellowBlockDetector on each.
# Usage: bash ~/q6a_vision_setup/scripts/run_yellow_block_regression.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$HOME/q6a_vision_setup"
TOOLS_DIR="$PROJECT_DIR/tools"
TESTS_DIR="$PROJECT_DIR/tests"
OUT_DIR="$PROJECT_DIR/logs/yellow_block_regression"

source "$SCRIPT_DIR/activate_env.sh"

echo ""
echo "========================================"
echo " Yellow Block Regression Test"
echo "========================================"
echo ""

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

# Define test cases: name, params
declare -A CASES
CASES=(
    ["1_dark_bg"]="--bg dark --box-x 500 --box-y 250 --box-w 200 --box-h 150"
    ["2_light_bg"]="--bg light --box-x 500 --box-y 250 --box-w 200 --box-h 150"
    ["3_small_block"]="--bg dark --box-x 400 --box-y 200 --box-w 80 --box-h 60"
    ["4_large_block"]="--bg dark --box-x 200 --box-y 100 --box-w 500 --box-h 400"
    ["5_blur"]="--bg dark --box-x 500 --box-y 250 --box-w 200 --box-h 150 --blur"
    ["6_noise"]="--bg dark --box-x 500 --box-y 250 --box-w 200 --box-h 150 --noise"
    ["7_off_center"]="--bg dark --box-x 900 --box-y 400 --box-w 180 --box-h 120"
)

# CSV header
CSV="$OUT_DIR/summary.csv"
echo "case,status,cx,cy,expected_cx,expected_cy,center_err,area,confidence,detect_ms,pass" > "$CSV"

PASS_COUNT=0
TOTAL_COUNT=0

for case_name in $(echo "${!CASES[@]}" | tr ' ' '\n' | sort); do
    params="${CASES[$case_name]}"
    CASE_DIR="$OUT_DIR/$case_name"
    mkdir -p "$CASE_DIR"

    echo "--- [$case_name] ---"

    # Generate image
    GEN_IMG="$CASE_DIR/synth.png"
    python3 "$TOOLS_DIR/generate_yellow_block_test.py" \
        --width 1280 --height 720 \
        $params \
        --out "$GEN_IMG" 2>&1 | tail -1

    # Read expected center from metadata
    META_JSON="${GEN_IMG%.png}.json"
    EXPECTED_CX=$(python3 -c "import json; m=json.load(open('$META_JSON')); print(f'{m[\"expected_center\"][0]:.1f}')")
    EXPECTED_CY=$(python3 -c "import json; m=json.load(open('$META_JSON')); print(f'{m[\"expected_center\"][1]:.1f}')")

    # Run static detection
    python3 "$TESTS_DIR/yellow_block_static_test.py" \
        --image "$GEN_IMG" \
        --out-dir "$CASE_DIR" 2>&1

    # Read result
    RESULT_JSON="$CASE_DIR/result.json"
    if [ -f "$RESULT_JSON" ]; then
        STATUS=$(python3 -c "import json; r=json.load(open('$RESULT_JSON')); print(r.get('status','LOST'))")
        CX=$(python3 -c "import json; r=json.load(open('$RESULT_JSON')); print(f'{r.get(\"cx\",0):.1f}')")
        CY=$(python3 -c "import json; r=json.load(open('$RESULT_JSON')); print(f'{r.get(\"cy\",0):.1f}')")
        AREA=$(python3 -c "import json; r=json.load(open('$RESULT_JSON')); print(f'{r.get(\"area\",0):.0f}')")
        CONF=$(python3 -c "import json; r=json.load(open('$RESULT_JSON')); print(r.get('confidence',0))")
        DMS=$(python3 -c "import json; r=json.load(open('$RESULT_JSON')); print(r.get('detect_ms',0))")

        # Center error
        CENTER_ERR=$(python3 -c "print(f'{(($CX - $EXPECTED_CX)**2 + ($CY - $EXPECTED_CY)**2)**0.5:.1f}')")

        # Pass criteria: status=OK, center_err < 10
        PASS=$(python3 -c "print('PASS' if '$STATUS' == 'OK' and float('$CENTER_ERR') < 10 else 'FAIL')")
    else
        STATUS="ERROR"
        CX="0"; CY="0"; AREA="0"; CONF="0"; DMS="0"; CENTER_ERR="999"; PASS="FAIL"
    fi

    echo "  status=$STATUS center_err=$CENTER_ERR pass=$PASS"
    echo "$case_name,$STATUS,$CX,$CY,$EXPECTED_CX,$EXPECTED_CY,$CENTER_ERR,$AREA,$CONF,$DMS,$PASS" >> "$CSV"

    TOTAL_COUNT=$((TOTAL_COUNT + 1))
    if [ "$PASS" = "PASS" ]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    fi
done

echo ""
echo "========================================"
echo " Regression Summary"
echo "========================================"
echo "  Total: $TOTAL_COUNT"
echo "  Pass:  $PASS_COUNT"
echo "  Fail:  $((TOTAL_COUNT - PASS_COUNT))"
echo "  Rate:  $(python3 -c "print(f'{$PASS_COUNT/$TOTAL_COUNT*100:.0f}%')")"
echo ""
echo "CSV: $CSV"
echo ""

# Print CSV as table
column -t -s',' "$CSV" 2>/dev/null || cat "$CSV"
