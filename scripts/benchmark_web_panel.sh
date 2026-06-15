#!/bin/bash
# Benchmark script for Q6A Web Debug Panel
# Usage: Start web_debug_panel.py first, then run this script.

LOG_DIR="$HOME/q6a_vision_setup/logs"
LOG_FILE="$LOG_DIR/web_panel_benchmark.txt"
PORT="${1:-8080}"
mkdir -p "$LOG_DIR"

{
echo "=========================================="
echo " Q6A Web Panel Benchmark"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo " Target: http://localhost:$PORT"
echo "=========================================="
echo ""

# Check if panel is running
if ! curl -s -o /dev/null -w "%{http_code}" "http://localhost:$PORT/api/status" | grep -q 200; then
    echo "[ERROR] Web panel not responding on port $PORT"
    echo "[ERROR] Start it first: python3 web_debug_panel.py --port $PORT"
    exit 1
fi

echo "=== 1. Initial Status ==="
curl -s "http://localhost:$PORT/api/status" | python3 -m json.tool 2>&1
echo ""

echo "=== 2. API Latency Test (10 requests) ==="
for i in $(seq 1 10); do
    start=$(date +%s%N)
    curl -s -o /dev/null "http://localhost:$PORT/api/status"
    end=$(date +%s%N)
    ms=$(( (end - start) / 1000000 ))
    echo "  Request $i: ${ms}ms"
done
echo ""

echo "=== 3. Stream Throughput Test (10 seconds) ==="
echo "  Connecting to /stream for 10 seconds..."
bytes=$(timeout 10 curl -s "http://localhost:$PORT/stream" 2>/dev/null | wc -c)
kb=$((bytes / 1024))
echo "  Received: ${bytes} bytes (${kb} KB) in 10 seconds"
echo "  Throughput: $((kb / 10)) KB/s"
echo ""

echo "=== 4. Status After Load ==="
curl -s "http://localhost:$PORT/api/status" | python3 -m json.tool 2>&1
echo ""

echo "=== 5. Performance Summary ==="
status=$(curl -s "http://localhost:$PORT/api/status")
echo "$status" | python3 -c "
import sys, json
d = json.load(sys.stdin)
p = d['perf']
pv = d['preview']
print(f'  capture_fps:    {p[\"capture_fps\"]}')
print(f'  detect_fps:     {p[\"detect_fps\"]}')
print(f'  stream_fps:     {p[\"stream_fps\"]}')
print(f'  detect_ms:      {p[\"detect_ms\"]}')
print(f'  jpeg_ms:        {p[\"jpeg_ms\"]}')
print(f'  preview:        {pv[\"width\"]}x{pv[\"height\"]}@{pv[\"fps\"]}')
print(f'  jpeg_quality:   {pv[\"jpeg_quality\"]}')
print(f'  clients:        {pv[\"client_count\"]}')
" 2>&1
echo ""

echo "=========================================="
echo " Benchmark Complete"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[INFO] Log saved to: $LOG_FILE"
