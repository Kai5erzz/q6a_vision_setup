#!/usr/bin/env python3
"""
High-Speed Camera WebView for Q6A Vision Setup.

Architecture:
- capture_thread: reads frames as fast as possible, stores latest_frame
- preview_thread: encodes and serves MJPEG at low preview_fps
- Web page shows real-time stats

WebView does NOT affect capture speed. Capture runs independently.

Clarity mode (--clarity-mode): prioritizes image sharpness over framerate.
- Defaults to 1280x720 MJPG 60fps, high-quality preview
- Computes and displays Laplacian sharpness score

Usage:
    source ~/q6a_vision_setup/scripts/activate_env.sh
    python3 web_highspeed_view.py --device /dev/video2 --width 640 --height 480 --fourcc MJPG --fps 400 --port 8090
    python3 web_highspeed_view.py --device /dev/video2 --clarity-mode --port 8090
"""

import argparse
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import fourcc_str

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
_latest_frame = {'frame': None, 'seq': 0, 'ts': 0.0}
_frame_lock = threading.Lock()

_latest_jpeg = {'bytes': None, 'seq': 0}
_jpeg_lock = threading.Lock()

camera_info = {
    'device': '', 'name': '', 'resolution': '', 'fourcc': '',
    'requested_fps': 0, 'actual_fps': 0, 'error': None,
}

perf = {
    'capture_fps': 0.0,
    'read_ms': 0.0,
    'read_ms_max': 0.0,
    'frame_age_ms': 0.0,
    'preview_fps': 0.0,
    'jpeg_ms': 0.0,
    'total_frames': 0,
    'dropped_estimate': 0,
    'laplacian_var': 0.0,
    'brightness_mean': 0.0,
    'mode': '',
}

preview_cfg = {
    'width': 640, 'height': 360, 'fps': 10, 'jpeg_quality': 60,
}

profile_state = {
    'name': '', 'use_case': '', 'expected_fps': 0,
}

_client_count = 0
_client_lock = threading.Lock()

log_buffer = []
LOG_MAX = 200

_clarity_mode = False
_draw_sharpness = False


def log_msg(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    log_buffer.append(line)
    if len(log_buffer) > LOG_MAX:
        log_buffer.pop(0)
    print(line)


# ---------------------------------------------------------------------------
# Capture thread
# ---------------------------------------------------------------------------

def capture_thread_fn(args):
    global _latest_frame

    log_msg(f"[CAPTURE] Opening {args.device}...")
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        camera_info['error'] = f"Cannot open {args.device}"
        log_msg(f"[ERROR] {camera_info['error']}")
        return

    # Set format
    fourcc_code = cv2.VideoWriter_fourcc(*args.fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    # Read actual
    actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    camera_info['device'] = args.device
    camera_info['resolution'] = f"{actual_w}x{actual_h}"
    camera_info['fourcc'] = actual_fourcc
    camera_info['requested_fps'] = args.fps
    camera_info['actual_fps'] = actual_fps
    camera_info['error'] = None

    log_msg(f"[CAPTURE] {args.device}: {actual_w}x{actual_h} {actual_fourcc} {actual_fps:.0f}fps")

    seq = 0
    win_start = time.monotonic()
    win_count = 0
    read_times = []

    while True:
        t0 = time.monotonic()
        ret, frame = cap.read()
        t1 = time.monotonic()

        if not ret:
            log_msg(f"[WARN] read() failed at seq={seq}")
            time.sleep(0.005)
            continue

        seq += 1
        win_count += 1
        read_ms = (t1 - t0) * 1000.0
        read_times.append(read_ms)

        with _frame_lock:
            _latest_frame['frame'] = frame
            _latest_frame['seq'] = seq
            _latest_frame['ts'] = t1

        perf['total_frames'] = seq
        perf['read_ms'] = round(read_ms, 2)

        # Clarity stats (every 5th frame to reduce CPU)
        if _clarity_mode and seq % 5 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            perf['laplacian_var'] = round(cv2.Laplacian(gray, cv2.CV_64F).var(), 1)
            perf['brightness_mean'] = round(float(np.mean(gray)), 1)

        # 1-second window stats
        now = time.monotonic()
        if now - win_start >= 1.0:
            perf['capture_fps'] = round(win_count / (now - win_start), 1)
            if read_times:
                perf['read_ms_max'] = round(max(read_times), 2)
            win_start = now
            win_count = 0
            read_times = []


# ---------------------------------------------------------------------------
# Preview / MJPEG stream
# ---------------------------------------------------------------------------

def _encode_preview(frame, quality, pw, ph):
    if frame is None:
        return None
    resized = cv2.resize(frame, (pw, ph))
    t0 = time.monotonic()
    _, jpeg = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    perf['jpeg_ms'] = round((time.monotonic() - t0) * 1000, 1)
    return jpeg.tobytes()


def generate_mjpeg():
    global _client_count
    with _client_lock:
        _client_count += 1

    pw, ph = preview_cfg['width'], preview_cfg['height']
    quality = preview_cfg['jpeg_quality']
    target_interval = 1.0 / preview_cfg['fps'] if preview_cfg['fps'] > 0 else 0.1
    last_seq = 0
    stream_count = 0
    win_start = time.monotonic()

    try:
        while True:
            t0 = time.monotonic()

            with _frame_lock:
                frame = _latest_frame['frame']
                frame_seq = _latest_frame['seq']
                frame_ts = _latest_frame['ts']

            if frame is None:
                time.sleep(0.02)
                continue

            # Frame age
            if frame_ts > 0:
                perf['frame_age_ms'] = round((time.monotonic() - frame_ts) * 1000, 1)

            # Encode only new frames
            if frame_seq != last_seq:
                # Draw overlay if enabled
                if _draw_sharpness and frame is not None:
                    vis = frame.copy()
                    h_v, w_v = vis.shape[:2]
                    info_lines = [
                        f"Sharpness: {perf.get('laplacian_var', 0):.1f}",
                        f"Brightness: {perf.get('brightness_mean', 0):.0f}",
                        f"FPS: {perf.get('capture_fps', 0):.1f}",
                        f"Mode: {perf.get('mode', '')}",
                    ]
                    for i, line in enumerate(info_lines):
                        cv2.putText(vis, line, (10, 25 + i * 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    jpeg_bytes = _encode_preview(vis, quality, pw, ph)
                else:
                    jpeg_bytes = _encode_preview(frame, quality, pw, ph)
                last_seq = frame_seq
                if jpeg_bytes:
                    with _jpeg_lock:
                        _latest_jpeg['bytes'] = jpeg_bytes
                        _latest_jpeg['seq'] = frame_seq
            else:
                with _jpeg_lock:
                    jpeg_bytes = _latest_jpeg['bytes']

            if jpeg_bytes is None:
                time.sleep(0.02)
                continue

            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
            stream_count += 1

            now = time.monotonic()
            if now - win_start >= 1.0:
                perf['preview_fps'] = round(stream_count / (now - win_start), 1)
                win_start = now
                stream_count = 0

            elapsed = time.monotonic() - t0
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)
    finally:
        with _client_lock:
            _client_count -= 1


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Q6A High-Speed Camera View</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0a0a12;color:#eee;font-family:'Segoe UI',Arial,sans-serif}
.header{background:#0d1b2a;padding:12px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px #1b2838}
.header h1{color:#00bfff;font-size:20px}
.header .badge{background:#ff6600;color:#fff;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:700}
.header .status{font-size:13px;color:#888}
.main{display:grid;grid-template-columns:1fr 340px;gap:0;min-height:calc(100vh - 52px)}
.video-area{position:relative;background:#000;display:flex;align-items:center;justify-content:center}
.video-area img{max-width:100%;max-height:calc(100vh - 52px)}
.sidebar{background:#0d1b2a;padding:15px;overflow-y:auto;max-height:calc(100vh - 52px)}
.section{margin-bottom:12px;background:#1b2838;border-radius:8px;padding:12px}
.section h3{color:#00bfff;font-size:12px;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px}
.row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.row .label{color:#888}
.row .value{color:#fff;font-weight:600}
.row .value.good{color:#00ff88}
.row .value.warn{color:#ff6600}
.row .value.bad{color:#ff4444}
</style>
</head>
<body>
<div class="header">
  <h1>High-Speed Camera</h1>
  <span class="badge">V4L2</span>
  <div class="status" id="headerStatus">Connecting...</div>
</div>
<div class="main">
  <div class="video-area"><img id="stream" src="/stream"></div>
  <div class="sidebar">
    <div class="section">
      <h3>Camera</h3>
      <div class="row"><span class="label">Device</span><span class="value" id="camDev">-</span></div>
      <div class="row"><span class="label">Resolution</span><span class="value" id="camRes">-</span></div>
      <div class="row"><span class="label">FOURCC</span><span class="value" id="camFourcc">-</span></div>
      <div class="row"><span class="label">Requested FPS</span><span class="value" id="camReqFps">-</span></div>
      <div class="row"><span class="label">V4L2 FPS</span><span class="value" id="camActualFps">-</span></div>
    </div>
    <div class="section">
      <h3>Capture Performance</h3>
      <div class="row"><span class="label">capture_fps</span><span class="value good" id="pCapFps">-</span></div>
      <div class="row"><span class="label">read_ms</span><span class="value" id="pReadMs">-</span></div>
      <div class="row"><span class="label">read_ms_max</span><span class="value" id="pReadMsMax">-</span></div>
      <div class="row"><span class="label">frame_age_ms</span><span class="value" id="pFrameAge">-</span></div>
      <div class="row"><span class="label">total_frames</span><span class="value" id="pTotal">-</span></div>
      <div class="row"><span class="label">mode</span><span class="value" id="pMode">-</span></div>
    </div>
    <div class="section" id="claritySection" style="display:none">
      <h3>Clarity</h3>
      <div class="row"><span class="label">laplacian_var</span><span class="value" id="cSharpness" style="color:#00ff88;font-size:16px">-</span></div>
      <div class="row"><span class="label">brightness</span><span class="value" id="cBrightness">-</span></div>
    </div>
    <div class="section">
      <h3>Preview</h3>
      <div class="row"><span class="label">preview_fps</span><span class="value" id="pPrvFps">-</span></div>
      <div class="row"><span class="label">preview_size</span><span class="value" id="pPrvSize">-</span></div>
      <div class="row"><span class="label">jpeg_ms</span><span class="value" id="pJpegMs">-</span></div>
      <div class="row"><span class="label">clients</span><span class="value" id="pClients">-</span></div>
    </div>
    <div class="section">
      <h3>Logs</h3>
      <div id="logBox" style="background:#050510;color:#0f0;font-family:monospace;font-size:10px;padding:6px;border-radius:4px;max-height:200px;overflow-y:auto;white-space:pre-wrap;"></div>
    </div>
  </div>
</div>
<script>
function poll(){
  fetch('/api/status').then(r=>r.json()).then(d=>{
    document.getElementById('headerStatus').textContent=
      `${d.camera.device} | ${d.camera.resolution} | cap=${d.perf.capture_fps}fps`;
    document.getElementById('camDev').textContent=d.camera.device;
    document.getElementById('camRes').textContent=d.camera.resolution;
    document.getElementById('camFourcc').textContent=d.camera.fourcc;
    document.getElementById('camReqFps').textContent=d.camera.requested_fps;
    document.getElementById('camActualFps').textContent=d.camera.actual_fps;
    let capEl=document.getElementById('pCapFps');
    capEl.textContent=d.perf.capture_fps;
    capEl.className='value '+(d.perf.capture_fps>=d.camera.requested_fps*0.9?'good':d.perf.capture_fps>=d.camera.requested_fps*0.5?'warn':'bad');
    document.getElementById('pReadMs').textContent=d.perf.read_ms;
    document.getElementById('pReadMsMax').textContent=d.perf.read_ms_max;
    document.getElementById('pFrameAge').textContent=d.perf.frame_age_ms;
    document.getElementById('pTotal').textContent=d.perf.total_frames;
    document.getElementById('pPrvFps').textContent=d.perf.preview_fps;
    document.getElementById('pPrvSize').textContent=d.preview.width+'x'+d.preview.height;
    document.getElementById('pJpegMs').textContent=d.perf.jpeg_ms;
    document.getElementById('pClients').textContent=d.preview.client_count;
    document.getElementById('pMode').textContent=d.perf.mode||'-';
    if(d.perf.laplacian_var>0){
      document.getElementById('claritySection').style.display='';
      document.getElementById('cSharpness').textContent=d.perf.laplacian_var;
      document.getElementById('cBrightness').textContent=d.perf.brightness_mean;
    }
  }).catch(()=>{});
}
function refreshLogs(){
  fetch('/api/logs').then(r=>r.json()).then(d=>{
    document.getElementById('logBox').textContent=d.logs.join('\n');
    document.getElementById('logBox').scrollTop=99999;
  }).catch(()=>{});
}
setInterval(poll,500);
setInterval(refreshLogs,3000);
poll();refreshLogs();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/stream')
def stream():
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={'Cache-Control': 'no-cache,no-store,must-revalidate',
                             'Pragma': 'no-cache', 'Expires': '0',
                             'X-Accel-Buffering': 'no'})


@app.route('/api/status')
def api_status():
    with _client_lock:
        cc = _client_count
    return jsonify({
        'camera': dict(camera_info),
        'perf': dict(perf),
        'preview': {**preview_cfg, 'client_count': cc},
        'profile': dict(profile_state),
    })


@app.route('/api/logs')
def api_logs():
    return jsonify({'logs': list(log_buffer)})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global _clarity_mode, _draw_sharpness

    parser = argparse.ArgumentParser(description="Q6A High-Speed Camera WebView")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--fps", type=int, default=400)
    parser.add_argument("--preview-fps", type=int, default=10)
    parser.add_argument("--preview-width", type=int, default=640)
    parser.add_argument("--preview-height", type=int, default=360)
    parser.add_argument("--jpeg-quality", type=int, default=60)
    parser.add_argument("--clarity-mode", action="store_true", default=False,
                        help="Prioritize clarity: 1280x720 MJPG 60fps, high-quality preview")
    parser.add_argument("--draw-sharpness", action="store_true", default=False,
                        help="Overlay sharpness/brightness/fps on preview")
    parser.add_argument("--profile-name", default="", help="Camera profile name for display")
    parser.add_argument("--profile-use-case", default="", help="Profile use case description")
    parser.add_argument("--profile-expected-fps", type=int, default=0, help="Expected capture FPS")
    args = parser.parse_args()

    # Clarity mode overrides defaults
    if args.clarity_mode:
        args.width = 1280
        args.height = 720
        args.fourcc = "MJPG"
        args.fps = 60
        args.preview_width = 960
        args.preview_height = 540
        args.preview_fps = 15
        args.jpeg_quality = 85
        _clarity_mode = True
        _draw_sharpness = True
        log_msg("[CONFIG] Clarity mode enabled")

    if args.draw_sharpness:
        _draw_sharpness = True

    preview_cfg['width'] = args.preview_width
    preview_cfg['height'] = args.preview_height
    preview_cfg['fps'] = args.preview_fps
    preview_cfg['jpeg_quality'] = args.jpeg_quality
    perf['mode'] = f"{args.width}x{args.height} {args.fourcc} {args.fps}fps" + (" CLARITY" if _clarity_mode else "")

    log_msg(f"[START] High-Speed Camera WebView")
    log_msg(f"[START] http://{args.host}:{args.port}/")

    profile_state['name'] = args.profile_name
    profile_state['use_case'] = args.profile_use_case
    profile_state['expected_fps'] = args.profile_expected_fps
    if args.profile_name:
        log_msg(f"[PROFILE] {args.profile_name} ({args.profile_use_case})")
    log_msg(f"[START] Capture: {args.device} {args.width}x{args.height} {args.fourcc} {args.fps}fps")
    log_msg(f"[START] Preview: {args.preview_width}x{args.preview_height} @{args.preview_fps}fps q={args.jpeg_quality}")

    threading.Thread(target=capture_thread_fn, args=(args,), daemon=True, name="capture").start()

    time.sleep(2)
    if camera_info['error']:
        log_msg(f"[WARNING] {camera_info['error']}")

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
