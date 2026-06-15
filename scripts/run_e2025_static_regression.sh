#!/usr/bin/env bash
# E2025 Static Regression Test
# Generates multiple synthetic target images and runs the detector on each.
# Outputs summary to logs/e2025_regression/summary.csv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

source "$PROJECT_DIR/scripts/activate_env.sh"

GEN="$PROJECT_DIR/tools/generate_e2025_target.py"
TEST="$PROJECT_DIR/tests/e2025_static_image_test.py"
REG_DIR="$PROJECT_DIR/logs/e2025_regression"
CSV="$REG_DIR/summary.csv"

rm -rf "$REG_DIR"
mkdir -p "$REG_DIR"

# CSV header
echo "case_name,status,black_found,red_rings_found,center_dot_found,laser_found,target_error_px,laser_error_px,err_error_px,detect_ms,pass" > "$CSV"

PASS_COUNT=0
TOTAL=0

run_case() {
    local name="$1"; shift
    local case_dir="$REG_DIR/$name"
    mkdir -p "$case_dir"

    echo ""
    echo "=== $name ==="

    # Generate
    python3 "$GEN" "$@" --out "$case_dir/target.png" > "$case_dir/gen_output.txt" 2>&1
    if [ $? -ne 0 ]; then
        echo "  [FAIL] Generation failed"
        echo "$name,GEN_FAIL,,,,,,,,,0,fail" >> "$CSV"
        TOTAL=$((TOTAL + 1))
        return
    fi

    # Rename metadata to match image
    if [ -f "$case_dir/target.json" ]; then
        : # already correct name from --out
    fi

    # Test
    python3 "$TEST" --image "$case_dir/target.png" --out-dir "$case_dir/result" > "$case_dir/test_output.txt" 2>&1
    if [ $? -ne 0 ]; then
        echo "  [FAIL] Test script failed"
        echo "$name,TEST_FAIL,,,,,,,,,0,fail" >> "$CSV"
        TOTAL=$((TOTAL + 1))
        return
    fi

    # Parse result.json
    local rjson="$case_dir/result/result.json"
    if [ ! -f "$rjson" ]; then
        echo "  [FAIL] No result.json"
        echo "$name,NO_RESULT,,,,,,,,,0,fail" >> "$CSV"
        TOTAL=$((TOTAL + 1))
        return
    fi

    local status=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('status',''))")
    local bf=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('black_frame',{}).get('found',False))")
    local rr=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('red_rings',{}).get('found',False))")
    local cd=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('center_dot',{}).get('found',False))")
    local ld=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('laser_dot',{}).get('found',False))")
    local te=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('target_error_px',''))")
    local le=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('laser_error_px',''))")
    local ee=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('err_error_px',''))")
    local ms=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('detect_ms',0))")
    local passed=$(python3 -c "import json; d=json.load(open('$rjson')); print(d.get('passed',False))")

    echo "  status=$status black=$bf rings=$rr dot=$cd laser=$ld te=$te le=$le ms=${ms}ms pass=$passed"

    echo "$name,$status,$bf,$rr,$cd,$ld,$te,$le,$ee,$ms,$passed" >> "$CSV"
    TOTAL=$((TOTAL + 1))
    if [ "$passed" = "True" ]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    fi
}

# --- Cases ---

run_case "case_01_standard_laser" \
    --with-laser --laser-x 540 --laser-y 730

run_case "case_02_no_laser" \
    --no-laser

run_case "case_03_blur_laser" \
    --with-laser --laser-x 540 --laser-y 730 --blur 2

run_case "case_04_perspective_laser" \
    --with-laser --laser-x 540 --laser-y 730 --perspective 0.05

run_case "case_05_dark_laser" \
    --with-laser --laser-x 540 --laser-y 730 --brightness 0.7

run_case "case_06_laser_top_left" \
    --with-laser --laser-x 400 --laser-y 600

run_case "case_07_laser_bottom_right" \
    --with-laser --laser-x 650 --laser-y 850

# --- Summary ---

echo ""
echo "=========================================="
echo " E2025 Regression Summary"
echo "=========================================="
echo ""

printf "  %-35s %-10s %-6s %-6s %-8s %-8s\n" "Case" "Status" "Pass" "Black" "Rings" "Laser"
printf "  %-35s %-10s %-6s %-6s %-8s %-8s\n" "----" "------" "----" "-----" "-----" "-----"

tail -n +2 "$CSV" | while IFS=',' read -r name status bf rr cd ld te le ee ms passed; do
    p="PASS"
    [ "$passed" = "False" ] && p="FAIL"
    printf "  %-35s %-10s %-6s %-6s %-8s %-8s\n" "$name" "$status" "$p" "$bf" "$rr" "$ld"
done

echo ""
FAIL_COUNT=$((TOTAL - PASS_COUNT))
echo "  Total: $TOTAL | Pass: $PASS_COUNT | Fail: $FAIL_COUNT"

# Average detect_ms
AVG_MS=$(tail -n +2 "$CSV" | awk -F',' '{sum+=$10; n++} END {if(n>0) printf "%.1f", sum/n; else print "0"}')
echo "  Avg detect_ms: $AVG_MS"

echo ""
echo "CSV: $CSV"
echo ""

if [ "$FAIL_COUNT" -gt 0 ]; then
    echo "[RESULT] SOME CASES FAILED"
    exit 1
else
    echo "[RESULT] ALL CASES PASSED"
    exit 0
fi
