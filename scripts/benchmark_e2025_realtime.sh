#!/usr/bin/env bash
# E2025 Realtime Benchmark
# Assumes web_e2025_vision.py is already running on port 8092.
# Polls /api/status 20 times and saves results.

set -euo pipefail

PORT="${1:-8092}"
REQUESTS=20
URL="http://127.0.0.1:${PORT}/api/status"
LOG_DIR="$HOME/q6a_vision_setup/logs"
LOG_FILE="$LOG_DIR/e2025_realtime_benchmark.txt"

mkdir -p "$LOG_DIR"

echo "========================================" | tee "$LOG_FILE"
echo " E2025 Realtime Benchmark"                  | tee -a "$LOG_FILE"
echo " $(date)"                                    | tee -a "$LOG_FILE"
echo " URL: $URL"                                  | tee -a "$LOG_FILE"
echo " Requests: $REQUESTS"                        | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

for i in $(seq 1 $REQUESTS); do
    RESP=$(curl -s --connect-timeout 2 --max-time 3 "$URL" 2>/dev/null || echo "")
    if [ -z "$RESP" ]; then
        echo "  [$i/$REQUESTS] No response (panel not running?)" | tee -a "$LOG_FILE"
    else
        echo "$RESP" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    perf = d.get('perf', {})
    result = d.get('result', {})
    timing = result.get('timing', {})
    cap = perf.get('capture_fps', '?')
    det = perf.get('detect_fps', '?')
    total = timing.get('total_ms', perf.get('detect_ms', '?'))
    black_ms = timing.get('black_frame_ms', '?')
    rings_ms = timing.get('red_rings_ms', '?')
    laser_ms = timing.get('laser_dot_ms', '?')
    status = result.get('status', '?')
    ex = result.get('err_x', '?')
    ey = result.get('err_y', '?')
    print(f'  [$i/$REQUESTS] cap={cap} det={det} total={total}ms black={black_ms}ms rings={rings_ms}ms laser={laser_ms}ms status={status} err=({ex},{ey})')
except Exception as e:
    print(f'  [$i/$REQUESTS] Parse error: {e}')
" 2>&1 | tee -a "$LOG_FILE"
    fi
    sleep 0.5
done

echo "" | tee -a "$LOG_FILE"
echo "Done. $(date)" | tee -a "$LOG_FILE"
echo "Log: $LOG_FILE"
