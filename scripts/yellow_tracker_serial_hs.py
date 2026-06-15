#!/usr/bin/env python3
"""
High-Speed Yellow Block Tracker with Serial Output + WebView.

Captures frames at 640x480 MJPG ~400fps (V4L2), detects the largest
yellow block via HSV threshold, and sends binary tracking packets
over serial at --send-rate Hz.

Built-in Flask WebView on --web-port (default 8095) for headless preview.

Default serial: /dev/ttyHS1 115200 (Q6A UART6 bluetooth)

Usage:
    python3 scripts/yellow_tracker_serial_hs.py --port /dev/ttyHS1 --send-rate 100
    python3 scripts/yellow_tracker_serial_hs.py --port /dev/ttyHS1 --hsv-lower 10,30,50 --hsv-upper 60,255,255
    python3 scripts/yellow_tracker_serial_hs.py --device /dev/video2 --width 640 --height 480
"""

import argparse
import os
import signal
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))
sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup/vision_app"))

from comm.protocol import encode_packet
from comm.messages import (
    MSG_VISION_TARGET, MSG_DEBUG_TEXT,
    pack_vision_target, pack_debug_text,
    VISION_OK, VISION_LOST,
)
from camera_utils import fourcc_str


# ---------------------------------------------------------------------------
# Inline yellow detector
# ---------------------------------------------------------------------------

class FastYellowDetector:
    """Minimal yellow block detector for high-speed tracking."""

    def __init__(self, hsv_lower=(15, 40, 60), hsv_upper=(50, 255, 255),
                 min_area=80, morph_kernel=5):
        self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
        self.min_area = min_area
        k = max(3, morph_kernel)
        if k % 2 == 0:
            k += 1
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.last_mask = None

    def detect(self, frame):
        """Return (valid, cx, cy, w, h, err_x, err_y, area, confidence)."""
        h_img, w_img = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        self.last_mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, -1, -1, 0, 0, 0, 0, 0, 0

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < self.min_area:
            return False, -1, -1, 0, 0, 0, 0, 0, 0

        x, y, bw, bh = cv2.boundingRect(largest)
        cx = int(x + bw // 2)
        cy = int(y + bh // 2)
        err_x = cx - w_img // 2
        err_y = cy - h_img // 2

        bbox_area = bw * bh
        fill_ratio = area / bbox_area if bbox_area > 0 else 0
        area_scale = min(area / 5000.0, 1.0)
        confidence = int(fill_ratio * area_scale * 1000)
        confidence = max(0, min(1000, confidence))

        return True, cx, cy, bw, bh, err_x, err_y, int(area), confidence


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

_running = True
_frame_data = {'frame': None, 'seq': 0, 'ts': 0.0}
_frame_lock = threading.Lock()

# Latest overlay for web preview
_overlay_data = {'frame': None, 'mask': None, 'seq': 0}
_overlay_lock = threading.Lock()

stats = {
    'capture_fps': 0.0,
    'send_hz': 0.0,
    'detect_ms': 0.0,
    'frames_total': 0,
    'packets_sent': 0,
    'target_valid': False,
    'cx': 0, 'cy': 0,
    'w': 0, 'h': 0,
    'err_x': 0, 'err_y': 0,
    'area_px': 0,
    'confidence': 0,
    'camera': '',
    'serial': '',
    'serial_ok': False,
}

log_buffer = []
LOG_MAX = 200


def log_msg(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    log_buffer.append(line)
    if len(log_buffer) > LOG_MAX:
        log_buffer.pop(0)
    print(line)


def signal_handler(sig, frame):
    global _running
    _running = False
    print("\n[STOP] Shutting down...", flush=True)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ---------------------------------------------------------------------------
# Capture thread (V4L2 high-speed)
# ---------------------------------------------------------------------------

def capture_thread_fn(args):
    global _frame_data

    log_msg(f"[CAPTURE] Opening {args.device} with V4L2...")
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        log_msg(f"[ERROR] Cannot open {args.device}")
        return

    fourcc_code = cv2.VideoWriter_fourcc(*'MJPG')
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    stats['camera'] = f"{args.device} {actual_w}x{actual_h} {actual_fourcc} {actual_fps:.0f}fps"
    log_msg(f"[CAMERA] {stats['camera']}")

    seq = 0
    win_start = time.monotonic()
    win_count = 0

    while _running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.001)
            continue

        seq += 1
        now = time.monotonic()

        with _frame_lock:
            _frame_data['frame'] = frame
            _frame_data['seq'] = seq
            _frame_data['ts'] = now

        win_count += 1
        stats['frames_total'] = seq

        if now - win_start >= 1.0:
            stats['capture_fps'] = round(win_count / (now - win_start), 1)
            win_start = now
            win_count = 0

    cap.release()
    log_msg("[CAPTURE] Released camera.")


# ---------------------------------------------------------------------------
# Detect + Send thread
# ---------------------------------------------------------------------------

def detect_send_thread_fn(args, detector):
    global _frame_data

    # Open serial
    ser = None
    try:
        import serial as pyserial
        ser = pyserial.Serial(port=args.port, baudrate=args.baud,
                              timeout=0, write_timeout=0.5)
        stats['serial'] = f"{args.port} @ {args.baud}"
        stats['serial_ok'] = True
        log_msg(f"[SERIAL] Opened {args.port} @ {args.baud}")
    except Exception as e:
        stats['serial'] = f"{args.port} FAILED"
        stats['serial_ok'] = False
        log_msg(f"[ERROR] Cannot open serial {args.port}: {e}")

    send_interval = 1.0 / args.send_rate if args.send_rate > 0 else 0.01
    seq = 0
    last_frame_seq = 0
    win_start = time.monotonic()
    win_count = 0

    while _running:
        with _frame_lock:
            if _frame_data['frame'] is None or _frame_data['seq'] == last_frame_seq:
                time.sleep(0.0005)
                continue
            frame = _frame_data['frame'].copy()
            frame_seq = _frame_data['seq']
        last_frame_seq = frame_seq

        # Detect
        t0 = time.monotonic()
        valid, cx, cy, bw, bh, err_x, err_y, area_px, conf = detector.detect(frame)
        detect_ms = (time.monotonic() - t0) * 1000.0
        stats['detect_ms'] = round(detect_ms, 2)

        # Draw overlay
        vis = frame.copy()
        h_img, w_img = vis.shape[:2]
        fcx, fcy = w_img // 2, h_img // 2
        cv2.drawMarker(vis, (fcx, fcy), (180, 180, 180),
                       cv2.MARKER_CROSS, 20, 1)
        if valid:
            x1 = cx - bw // 2
            y1 = cy - bh // 2
            cv2.rectangle(vis, (x1, y1), (x1 + bw, y1 + bh), (0, 255, 255), 2)
            cv2.circle(vis, (cx, cy), 5, (0, 255, 255), -1)
            cv2.line(vis, (fcx, fcy), (cx, cy), (0, 200, 200), 1)
        info = (f"cap={stats['capture_fps']:.0f} send={stats['send_hz']:.0f} "
                f"detect={detect_ms:.1f}ms err=({err_x},{err_y}) conf={conf}")
        cv2.putText(vis, info, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1)

        with _overlay_lock:
            _overlay_data['frame'] = vis
            _overlay_data['mask'] = detector.last_mask
            _overlay_data['seq'] = frame_seq

        # Build payload using comm protocol
        status = VISION_OK if valid else VISION_LOST
        pkt_cx = float(cx) if valid else 0.0
        pkt_cy = float(cy) if valid else 0.0
        pkt_ex = float(err_x) if valid else 0.0
        pkt_ey = float(err_y) if valid else 0.0
        pkt_conf = float(conf) / 1000.0 if valid else 0.0  # normalize 0~1000 -> 0.0~1.0

        payload = pack_vision_target(
            status=status,
            target_id=0,
            cx=pkt_cx, cy=pkt_cy,
            err_x=pkt_ex, err_y=pkt_ey,
            confidence=pkt_conf,
        )
        frame_bytes = encode_packet(MSG_VISION_TARGET, seq, payload)

        if ser:
            try:
                ser.write(frame_bytes)
                stats['serial_ok'] = True
            except Exception as e:
                stats['serial_ok'] = False
                if seq % 100 == 0:
                    log_msg(f"[WARN] Serial write failed: {e}")

        seq = (seq + 1) & 0xFFFF
        stats['packets_sent'] += 1
        stats['target_valid'] = valid
        stats['cx'] = cx if valid else -1
        stats['cy'] = cy if valid else -1
        stats['w'] = bw if valid else 0
        stats['h'] = bh if valid else 0
        stats['err_x'] = err_x if valid else 0
        stats['err_y'] = err_y if valid else 0
        stats['area_px'] = area_px if valid else 0
        stats['confidence'] = conf if valid else 0

        win_count += 1
        now = time.monotonic()
        if now - win_start >= 1.0:
            stats['send_hz'] = round(win_count / (now - win_start), 1)
            win_start = now
            win_count = 0

        elapsed = time.monotonic() - t0
        sleep_time = send_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    if ser:
        ser.close()
        log_msg("[SERIAL] Closed serial port.")


# ---------------------------------------------------------------------------
# Stats thread
# ---------------------------------------------------------------------------

def stats_thread_fn():
    while _running:
        time.sleep(2.0)
        if not _running:
            break
        v = stats
        valid_str = "OK" if v['target_valid'] else "LOST"
        log_msg(f"[STATS] cap={v['capture_fps']:.0f} send={v['send_hz']:.0f} "
                f"detect={v['detect_ms']:.1f}ms pkts={v['packets_sent']} "
                f"target={valid_str} err=({v['err_x']},{v['err_y']}) conf={v['confidence']}")


# ---------------------------------------------------------------------------
# MJPEG generator for web preview
# ---------------------------------------------------------------------------

_client_count = 0
_client_lock = threading.Lock()


def generate_mjpeg(overlay_key='frame'):
    """Yield MJPEG frames for Flask response."""
    global _client_count
    with _client_lock:
        _client_count += 1

    last_seq = 0
    try:
        while _running:
            with _overlay_lock:
                img = _overlay_data[overlay_key]
                seq = _overlay_data['seq']

            if img is None:
                time.sleep(0.02)
                continue

            if overlay_key == 'mask' and len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            if seq != last_seq:
                _, jpeg = cv2.imencode('.jpg', img,
                                       [cv2.IMWRITE_JPEG_QUALITY, 70])
                jpeg_bytes = jpeg.tobytes()
                last_seq = seq
            else:
                time.sleep(0.01)
                continue

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
    finally:
        with _client_lock:
            _client_count -= 1


# ---------------------------------------------------------------------------
# Flask web server
# ---------------------------------------------------------------------------

def web_thread_fn(args):
    from flask import Flask, Response, jsonify, render_template_string
    from flask_cors import CORS

    app = Flask(__name__)
    CORS(app)

    HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Yellow Tracker HS</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#111;color:#eee;font-family:'Segoe UI',Arial,sans-serif}
.header{background:#1a1a2e;padding:12px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px solid #b8860b}
.header h1{color:#ffd700;font-size:20px}
.header .st{font-size:13px;color:#888}
.main{display:grid;grid-template-columns:1fr 340px;gap:0;min-height:calc(100vh - 52px)}
.video{background:#000;display:flex;align-items:center;justify-content:center}
.video img{max-width:100%;max-height:calc(100vh - 52px)}
.side{background:#1a1a2e;padding:15px;overflow-y:auto;max-height:calc(100vh - 52px)}
.sec{margin-bottom:12px;background:#16213e;border-radius:8px;padding:12px}
.sec h3{color:#ffd700;font-size:12px;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px}
.r{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.r .l{color:#888}.r .v{color:#fff;font-weight:600}
.r .v.ok{color:#ffd700}.r .v.lost{color:#ff4444}
.view-toggle{display:flex;gap:4px;margin-bottom:8px}
.view-toggle .btn{flex:1;text-align:center;padding:5px;border:none;border-radius:4px;cursor:pointer;font-size:11px;font-weight:600}
.btn.active{background:#ffd700;color:#111}.btn.gray{background:#444;color:#eee}
.log-box{background:#0a0a1a;color:#0f0;font-family:monospace;font-size:10px;padding:6px;border-radius:4px;max-height:140px;overflow-y:auto;white-space:pre-wrap}
</style></head><body>
<div class="header">
<h1>Yellow Tracker HS</h1>
<div class="st" id="hd">Connecting...</div>
</div>
<div class="main">
<div class="video"><img id="vs" src="/stream"></div>
<div class="side">
<div class="sec"><h3>Camera</h3>
<div class="r"><span class="l">device</span><span class="v" id="cDev">-</span></div>
<div class="r"><span class="l">capture_fps</span><span class="v" id="cFps">-</span></div>
</div>
<div class="sec"><h3>Serial</h3>
<div class="r"><span class="l">port</span><span class="v" id="sPort">-</span></div>
<div class="r"><span class="l">send_hz</span><span class="v" id="sHz">-</span></div>
<div class="r"><span class="l">packets</span><span class="v" id="sPkts">-</span></div>
<div class="r"><span class="l">serial_ok</span><span class="v" id="sOk">-</span></div>
</div>
<div class="sec"><h3>Target</h3>
<div class="r"><span class="l">status</span><span class="v" id="tSt">-</span></div>
<div class="r"><span class="l">cx</span><span class="v" id="tCx">-</span></div>
<div class="r"><span class="l">cy</span><span class="v" id="tCy">-</span></div>
<div class="r"><span class="l">err_x</span><span class="v" id="tEx">-</span></div>
<div class="r"><span class="l">err_y</span><span class="v" id="tEy">-</span></div>
<div class="r"><span class="l">w x h</span><span class="v" id="tWh">-</span></div>
<div class="r"><span class="l">area_px</span><span class="v" id="tArea">-</span></div>
<div class="r"><span class="l">confidence</span><span class="v" id="tConf">-</span></div>
<div class="r"><span class="l">detect_ms</span><span class="v" id="tMs">-</span></div>
</div>
<div class="sec"><h3>View</h3>
<div class="view-toggle">
<button class="btn active" id="bOv" onclick="setV('overlay')">Overlay</button>
<button class="btn gray" id="bMk" onclick="setV('mask')">Mask</button>
</div></div>
<div class="sec"><h3>Logs <button class="btn gray" onclick="rL()">Refresh</button></h3>
<div class="log-box" id="lg">-</div></div>
</div></div>
<script>
let cv='overlay';
function setV(v){cv=v;document.getElementById('vs').src=v==='mask'?'/mask':'/stream';
document.getElementById('bOv').className=v==='overlay'?'btn active':'btn gray';
document.getElementById('bMk').className=v==='mask'?'btn active':'btn gray';}
function poll(){fetch('/api/status').then(r=>r.json()).then(d=>{
document.getElementById('hd').textContent=d.camera+' | cap='+d.capture_fps+' send='+d.send_hz;
document.getElementById('cDev').textContent=d.camera;
document.getElementById('cFps').textContent=d.capture_fps;
document.getElementById('sPort').textContent=d.serial;
document.getElementById('sHz').textContent=d.send_hz;
document.getElementById('sPkts').textContent=d.packets_sent;
let sk=document.getElementById('sOk');sk.textContent=d.serial_ok?'OK':'FAIL';
sk.className='v '+(d.serial_ok?'ok':'lost');
let st=document.getElementById('tSt');st.textContent=d.target_valid?'OK':'LOST';
st.className='v '+(d.target_valid?'ok':'lost');
document.getElementById('tCx').textContent=d.cx;
document.getElementById('tCy').textContent=d.cy;
document.getElementById('tEx').textContent=d.err_x;
document.getElementById('tEy').textContent=d.err_y;
document.getElementById('tWh').textContent=d.w+' x '+d.h;
document.getElementById('tArea').textContent=d.area_px;
document.getElementById('tConf').textContent=d.confidence;
document.getElementById('tMs').textContent=d.detect_ms;
}).catch(()=>{});}
function rL(){fetch('/api/logs').then(r=>r.json()).then(d=>{
document.getElementById('lg').textContent=d.logs.join('\n');
let b=document.getElementById('lg');b.scrollTop=b.scrollHeight;});}
setInterval(poll,500);setInterval(rL,3000);poll();rL();
</script></body></html>"""

    @app.route('/')
    def index():
        return render_template_string(HTML)

    @app.route('/stream')
    def stream():
        return Response(generate_mjpeg('frame'),
                        mimetype='multipart/x-mixed-replace; boundary=frame',
                        headers={'Cache-Control': 'no-cache'})

    @app.route('/mask')
    def mask_stream():
        return Response(generate_mjpeg('mask'),
                        mimetype='multipart/x-mixed-replace; boundary=frame',
                        headers={'Cache-Control': 'no-cache'})

    @app.route('/api/status')
    def api_status():
        with _client_lock:
            cc = _client_count
        d = dict(stats)
        d['client_count'] = cc
        d['frames_total'] = stats['frames_total']
        return jsonify(d)

    @app.route('/api/logs')
    def api_logs():
        return jsonify({'logs': list(log_buffer)})

    log_msg(f"[WEB] Starting on http://0.0.0.0:{args.web_port}/")
    app.run(host='0.0.0.0', port=args.web_port,
            threaded=True, use_reloader=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="High-Speed Yellow Block Tracker with Serial + WebView")
    parser.add_argument("--device", default=None,
                        help="Camera device (auto-detect if not set)")
    parser.add_argument("--port", default="/dev/ttyHS1",
                        help="Serial port (default: /dev/ttyHS1)")
    parser.add_argument("--baud", type=int, default=115200,
                        help="Baud rate (default: 115200)")
    parser.add_argument("--width", type=int, default=640,
                        help="Capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480,
                        help="Capture height (default: 480)")
    parser.add_argument("--fps", type=int, default=400,
                        help="Capture FPS (default: 400)")
    parser.add_argument("--send-rate", type=int, default=200,
                        help="Serial send rate Hz (default: 200)")
    parser.add_argument("--web-port", type=int, default=8095,
                        help="Web preview port (default: 8095)")
    parser.add_argument("--min-area", type=int, default=80,
                        help="Min contour area (default: 80)")
    parser.add_argument("--hsv-lower", type=str, default="15,40,60",
                        help="HSV lower bound H,S,V (default: 15,40,60)")
    parser.add_argument("--hsv-upper", type=str, default="50,255,255",
                        help="HSV upper bound H,S,V (default: 50,255,255)")
    args = parser.parse_args()

    hsv_lower = tuple(int(x) for x in args.hsv_lower.split(','))
    hsv_upper = tuple(int(x) for x in args.hsv_upper.split(','))

    # Auto-detect camera
    if args.device is None:
        from camera_utils import auto_detect_camera
        dev, name = auto_detect_camera(fourcc="MJPG",
                                       width=args.width,
                                       height=args.height,
                                       fps=args.fps)
        if dev is None:
            print("[ERROR] No camera found. Use --device to specify.")
            sys.exit(1)
        args.device = dev
        print(f"[CAMERA] Auto-detected: {dev} ({name})")

    print(f"[START] Yellow Tracker HS")
    print(f"  Camera: {args.device} {args.width}x{args.height}@{args.fps}fps")
    print(f"  Serial: {args.port} @ {args.baud}")
    print(f"  Send rate: {args.send_rate} Hz")
    print(f"  Web: http://0.0.0.0:{args.web_port}/")
    print()

    detector = FastYellowDetector(
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        min_area=args.min_area,
    )

    # Start threads
    threading.Thread(target=capture_thread_fn, args=(args,),
                     daemon=True, name="capture").start()
    threading.Thread(target=detect_send_thread_fn, args=(args, detector),
                     daemon=True, name="detect_send").start()
    threading.Thread(target=stats_thread_fn,
                     daemon=True, name="stats").start()

    time.sleep(1.5)
    if stats['camera']:
        log_msg(f"[READY] Camera OK. Serial {'OK' if stats['serial_ok'] else 'FAIL'}.")

    # Flask in daemon thread so Ctrl+C works in main thread
    threading.Thread(target=web_thread_fn, args=(args,),
                     daemon=True, name="web").start()

    # Main thread waits for shutdown signal
    while _running:
        time.sleep(0.3)

    time.sleep(0.5)
    print("[DONE] Exited cleanly.", flush=True)


if __name__ == "__main__":
    main()
