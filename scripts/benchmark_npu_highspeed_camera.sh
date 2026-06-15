#!/usr/bin/env bash
# Benchmark NPU YOLO + High-Speed Camera panel
# Requests /api/status multiple times and saves results

set -uo pipefail

PORT="${1:-8091}"
REQUESTS="${2:-10}"
LOG_DIR="$HOME/q6a_vision_setup/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/npu_highspeed_camera_benchmark.txt"

URL="http://127.0.0.1:${PORT}/api/status"

echo "=========================================="
echo " NPU YOLO + High-Speed Camera Benchmark"
echo " $(date)"
echo "=========================================="
echo "URL:       $URL"
echo "Requests:  $REQUESTS"
echo "Log:       $LOG_FILE"
echo ""

{
echo "=========================================="
echo " NPU YOLO + High-Speed Camera Benchmark"
echo " $(date)"
echo "=========================================="
echo "URL: $URL"
echo ""

for i in $(seq 1 "$REQUESTS"); do
    echo "--- Request $i/$REQUESTS ---"
    RESP=$(curl -s --connect-timeout 3 --max-time 5 "$URL" 2>&1)
    if [ $? -eq 0 ] && [ -n "$RESP" ]; then
        echo "$RESP" | python3 -m json.tool 2>/dev/null || echo "$RESP"
    else
        echo "[ERROR] curl failed or no response"
    fi
    echo ""
    sleep 1
done

echo "=========================================="
echo " Done. $(date)"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[OK] Saved to: $LOG_FILE"
