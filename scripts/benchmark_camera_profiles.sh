#!/usr/bin/env bash
# Benchmark both camera profiles: yolo_clear and e2025_fast.
# Measures OpenCV read_fps, Laplacian sharpness, brightness for each profile mode.
# Also checks running web panels for live stats.
#
# Usage: bash scripts/benchmark_camera_profiles.sh [device]
#   device defaults to /dev/video2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

DEVICE="${1:-/dev/video2}"
LOG_DIR="$PROJECT_DIR/logs"
LOG_TXT="$LOG_DIR/camera_profiles_benchmark.txt"
LOG_CSV="$LOG_DIR/camera_profiles_benchmark.csv"
PY_BENCH="$PROJECT_DIR/tools/exposure_gain_sweep.py"

mkdir -p "$LOG_DIR"

source "$PROJECT_DIR/scripts/activate_env.sh"

echo "========================================" | tee "$LOG_TXT"
echo " Camera Profiles Benchmark"               | tee -a "$LOG_TXT"
echo " $(date)"                                  | tee -a "$LOG_TXT"
echo " Device: $DEVICE"                          | tee -a "$LOG_TXT"
echo "========================================" | tee -a "$LOG_TXT"

# CSV header
echo "profile,width,height,fourcc,requested_fps,read_fps,laplacian_var,brightness_mean,capture_fps_panel,npu_fps_panel,infer_ms_panel,detect_fps_panel,detect_ms_panel,target_ok_rate,laser_ok_rate,err_rms_px" > "$LOG_CSV"

# ---------------------------------------------------------------------------
# Helper: quick OpenCV benchmark for a given mode
# ---------------------------------------------------------------------------
run_opencv_bench() {
    local label="$1" width="$2" height="$3" fourcc="$4" fps="$5"

    echo "" | tee -a "$LOG_TXT"
    echo "--- [$label] ${width}x${height} ${fourcc} ${fps}fps ---" | tee -a "$LOG_TXT"

    python3 - "$DEVICE" "$width" "$height" "$fourcc" "$fps" <<'PYEOF' 2>&1 | tee -a "$LOG_TXT"
import sys, time, cv2, numpy as np

dev, w, h, fourcc, fps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])

cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
if not cap.isOpened():
    print(f"  [ERROR] Cannot open {dev}")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
cap.set(cv2.CAP_PROP_FPS, fps)
try:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
except:
    pass

# Warm up
t0 = time.monotonic()
while time.monotonic() - t0 < 1.0:
    cap.read()

# Measure 5 seconds
frames = 0
sharpness_vals = []
brightness_vals = []
start = time.monotonic()
while time.monotonic() - start < 5.0:
    ret, frame = cap.read()
    if not ret:
        continue
    frames += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness_vals.append(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_vals.append(float(np.mean(gray)))

elapsed = time.monotonic() - start
cap.release()

read_fps = frames / elapsed if elapsed > 0 else 0
lap = float(np.mean(sharpness_vals)) if sharpness_vals else 0
bright = float(np.mean(brightness_vals)) if brightness_vals else 0

print(f"  read_fps:    {read_fps:.1f}")
print(f"  laplacian:   {lap:.1f}")
print(f"  brightness:  {bright:.1f}")

# Output machine-readable line for CSV parsing
print(f"CSV_DATA|{read_fps:.1f}|{lap:.1f}|{bright:.1f}")
PYEOF
}

# ---------------------------------------------------------------------------
# Helper: check running panel API
# ---------------------------------------------------------------------------
check_panel_api() {
    local port="$1" label="$2"

    echo "  Checking $label panel at localhost:$port ..." | tee -a "$LOG_TXT"
    local resp
    resp=$(curl -s --connect-timeout 2 "http://localhost:$port/api/status" 2>/dev/null || echo "")

    if [ -z "$resp" ]; then
        echo "  [INFO] $label panel not running (port $port)" | tee -a "$LOG_TXT"
        echo "N/A|N/A|N/A|N/A|N/A|N/A|N/A"
        return
    fi

    echo "$resp" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    perf = d.get('perf', {})
    cap_fps = perf.get('capture_fps', 'N/A')
    npu_fps = perf.get('npu_fps', 'N/A')
    infer_ms = perf.get('infer_ms', 'N/A')
    det_fps = perf.get('detect_fps', 'N/A')
    det_ms = perf.get('detect_ms', 'N/A')
    t_ok = perf.get('target_ok_rate', 'N/A')
    l_ok = perf.get('laser_ok_rate', 'N/A')
    e_rms = perf.get('err_rms_px', 'N/A')
    print(f'{cap_fps}|{npu_fps}|{infer_ms}|{det_fps}|{det_ms}|{t_ok}|{l_ok}|{e_rms}')
except:
    print('ERR|ERR|ERR|ERR|ERR|ERR|ERR|ERR')
" 2>/dev/null || echo "ERR|ERR|ERR|ERR|ERR|ERR|ERR|ERR"
}

# ---------------------------------------------------------------------------
# Profile 1: yolo_clear
# ---------------------------------------------------------------------------
echo "" | tee -a "$LOG_TXT"
echo "========================================" | tee -a "$LOG_TXT"
echo " Profile: yolo_clear"                      | tee -a "$LOG_TXT"
echo " 1280x720 MJPG 60fps (expected ~35fps)"    | tee -a "$LOG_TXT"
echo "========================================" | tee -a "$LOG_TXT"

YBENCH=$(run_opencv_bench "yolo_clear" 1280 720 MJPG 60)
Y_CSV=$(echo "$YBENCH" | grep "^CSV_DATA|" | tail -1 | sed 's/CSV_DATA|//')
Y_FPS=$(echo "$Y_CSV" | cut -d'|' -f1)
Y_LAP=$(echo "$Y_CSV" | cut -d'|' -f2)
Y_BRI=$(echo "$Y_CSV" | cut -d'|' -f3)

YPANEL=$(check_panel_api 8082 "NPU YOLO")
echo "  Panel data: $YPANEL" | tee -a "$LOG_TXT"

echo "yolo_clear,1280,720,MJPG,60,$Y_FPS,$Y_LAP,$Y_BRI,$YPANEL" >> "$LOG_CSV"

# ---------------------------------------------------------------------------
# Profile 2: e2025_fast
# ---------------------------------------------------------------------------
echo "" | tee -a "$LOG_TXT"
echo "========================================" | tee -a "$LOG_TXT"
echo " Profile: e2025_fast"                       | tee -a "$LOG_TXT"
echo " 640x480 MJPG 200fps (expected ~100fps)"   | tee -a "$LOG_TXT"
echo "========================================" | tee -a "$LOG_TXT"

EBENCH=$(run_opencv_bench "e2025_fast" 640 480 MJPG 200)
E_CSV=$(echo "$EBENCH" | grep "^CSV_DATA|" | tail -1 | sed 's/CSV_DATA|//')
E_FPS=$(echo "$E_CSV" | cut -d'|' -f1)
E_LAP=$(echo "$E_CSV" | cut -d'|' -f2)
E_BRI=$(echo "$E_CSV" | cut -d'|' -f3)

EPANEL=$(check_panel_api 8092 "E2025 Vision")
echo "  Panel data: $EPANEL" | tee -a "$LOG_TXT"

echo "e2025_fast,640,480,MJPG,200,$E_FPS,$E_LAP,$E_BRI,$EPANEL" >> "$LOG_CSV"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "" | tee -a "$LOG_TXT"
echo "========================================" | tee -a "$LOG_TXT"
echo " SUMMARY"                                  | tee -a "$LOG_TXT"
echo "========================================" | tee -a "$LOG_TXT"
echo "" | tee -a "$LOG_TXT"
printf "  %-15s %8s %10s %10s\n" "Profile" "read_fps" "sharpness" "brightness" | tee -a "$LOG_TXT"
printf "  %-15s %8s %10s %10s\n" "-------" "--------" "---------" "----------" | tee -a "$LOG_TXT"
printf "  %-15s %8s %10s %10s\n" "yolo_clear" "$Y_FPS" "$Y_LAP" "$Y_BRI" | tee -a "$LOG_TXT"
printf "  %-15s %8s %10s %10s\n" "e2025_fast" "$E_FPS" "$E_LAP" "$E_BRI" | tee -a "$LOG_TXT"
echo "" | tee -a "$LOG_TXT"
echo "CSV: $LOG_CSV" | tee -a "$LOG_TXT"
echo "Log: $LOG_TXT" | tee -a "$LOG_TXT"
echo "" | tee -a "$LOG_TXT"
echo "Done. $(date)" | tee -a "$LOG_TXT"
