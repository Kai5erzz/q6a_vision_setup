#!/bin/bash
# Benchmark YOLO Person Detection Web Panel
# Usage: Start web_debug_panel.py with --detector yolo_person first, then run this script.

LOG_DIR="$HOME/q6a_vision_setup/logs"
LOG_FILE="$LOG_DIR/yolo_person_benchmark.txt"
PORT="${1:-8080}"
mkdir -p "$LOG_DIR"

{
echo "=========================================="
echo " Q6A YOLO Person Benchmark"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo " Target: http://localhost:$PORT"
echo "=========================================="
echo ""

# Check if panel is running
if ! curl -s -o /dev/null -w "%{http_code}" "http://localhost:$PORT/api/status" | grep -q 200; then
    echo "[ERROR] Web panel not responding on port $PORT"
    echo "[ERROR] Start it first:"
    echo "  python3 web_debug_panel.py --port $PORT --detector yolo_person"
    exit 1
fi

echo "=== 1. Initial Status ==="
curl -s "http://localhost:$PORT/api/status" | python3 -c "
import sys, json
d = json.load(sys.stdin)
print(f'Camera: {d[\"camera\"][\"device\"]} ({d[\"camera\"][\"resolution\"]})')
print(f'Detector: {d[\"detector\"][\"type\"]}')
print(f'YOLO model: {d[\"yolo\"][\"model_path\"]}')
print(f'YOLO imgsz: {d[\"yolo\"][\"imgsz\"]}')
print(f'YOLO conf: {d[\"yolo\"][\"conf\"]}')
print(f'YOLO error: {d[\"yolo\"][\"error\"] or \"none\"}')
" 2>&1
echo ""

echo "=== 2. Performance Test (10 requests, 1s间隔) ==="
echo "  capture_fps  detect_fps  yolo_fps  infer_ms  det_count  status"
echo "  -----------  ----------  --------  --------  ---------  ------"
for i in $(seq 1 10); do
    status=$(curl -s "http://localhost:$PORT/api/status")
    echo "$status" | python3 -c "
import sys, json
d = json.load(sys.stdin)
p = d['perf']
y = d['yolo']
t = d['target']
print(f'  {p[\"capture_fps\"]:>11.1f}  {p[\"detect_fps\"]:>10.1f}  {y[\"yolo_fps\"]:>8.1f}  {y[\"infer_ms\"]:>8.1f}  {y[\"detection_count\"]:>9d}  {t[\"status\"]}')
" 2>&1
    sleep 1
done
echo ""

echo "=== 3. Target Info ==="
curl -s "http://localhost:$PORT/api/target" | python3 -m json.tool 2>&1
echo ""

echo "=== 4. Final Status ==="
curl -s "http://localhost:$PORT/api/status" | python3 -c "
import sys, json
d = json.load(sys.stdin)
p = d['perf']
y = d['yolo']
pv = d['preview']
print('Performance Summary:')
print(f'  capture_fps:    {p[\"capture_fps\"]}')
print(f'  detect_fps:     {p[\"detect_fps\"]}')
print(f'  yolo_fps:       {y[\"yolo_fps\"]}')
print(f'  infer_ms:       {y[\"infer_ms\"]}')
print(f'  detection_count: {y[\"detection_count\"]}')
print(f'  preview:        {pv[\"width\"]}x{pv[\"height\"]}@{pv[\"fps\"]}')
print(f'  stream_fps:     {pv[\"stream_fps\"]}')
print(f'  clients:        {pv[\"client_count\"]}')
" 2>&1
echo ""

echo "=========================================="
echo " Benchmark Complete"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[INFO] Log saved to: $LOG_FILE"
