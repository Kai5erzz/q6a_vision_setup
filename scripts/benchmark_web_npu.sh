#!/usr/bin/env bash
# Benchmark Q6A NPU YOLO Web Debug Panel
# Output: ~/q6a_vision_setup/logs/web_npu_benchmark.txt

LOG=~/q6a_vision_setup/logs/web_npu_benchmark.txt
PORT="${1:-8082}"
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A NPU Web Panel Benchmark"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo " Target: http://localhost:$PORT"
echo "=========================================="
echo ""

# Check if panel is running
if ! curl -s -o /dev/null -w "%{http_code}" "http://localhost:$PORT/api/status" | grep -q 200; then
    echo "[ERROR] NPU Web panel not responding on port $PORT"
    echo "[ERROR] Start it first: bash ~/q6a_vision_setup/scripts/start_web_npu.sh"
    exit 1
fi

echo "=== Performance Test (10 requests) ==="
echo "  capture_fps  npu_fps  infer_ms  stream_fps  det_count  status"
echo "  -----------  -------  --------  ----------  ---------  ------"
for i in $(seq 1 10); do
    status=$(curl -s "http://localhost:$PORT/api/status")
    echo "$status" | python3 -c "
import sys, json
d = json.load(sys.stdin)
p = d['perf']
t = d['target']
print(f'  {p[\"capture_fps\"]:>11.1f}  {p[\"npu_fps\"]:>7.1f}  {p[\"infer_ms\"]:>8.1f}  {p[\"stream_fps\"]:>10.1f}  {p[\"detection_count\"]:>9d}  {t[\"status\"]}')
" 2>&1
    sleep 1
done
echo ""

echo "=== Target Info ==="
curl -s "http://localhost:$PORT/api/target" | python3 -m json.tool 2>&1
echo ""

echo "=== Final Status ==="
curl -s "http://localhost:$PORT/api/status" | python3 -c "
import sys, json
d = json.load(sys.stdin)
p = d['perf']
pv = d['preview']
t = d['target']
print('NPU YOLO Performance Summary:')
print(f'  capture_fps:    {p[\"capture_fps\"]}')
print(f'  npu_fps:        {p[\"npu_fps\"]}')
print(f'  infer_ms:       {p[\"infer_ms\"]}')
print(f'  stream_fps:     {p[\"stream_fps\"]}')
print(f'  jpeg_ms:        {p[\"jpeg_ms\"]}')
print(f'  detection_count:{p[\"detection_count\"]}')
print(f'  preview:        {pv[\"width\"]}x{pv[\"height\"]}@{pv[\"fps\"]}')
print(f'  target_status:  {t[\"status\"]}')
print(f'  target_class:   {t[\"class_name\"]}')
print(f'  confidence:     {t[\"confidence\"]}')
" 2>&1
echo ""

echo "=========================================="
echo " Benchmark Complete"
echo "=========================================="

} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
