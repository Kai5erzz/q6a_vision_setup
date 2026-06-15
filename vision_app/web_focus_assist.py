#!/usr/bin/env python3
"""
Focus Assist WebView - real-time sharpness score for manual lens focusing.

Shows a large focus score number that updates in real-time.
Use this while physically rotating the lens to find the sharpest focus.

Usage:
    source ~/q6a_vision_setup/scripts/activate_env.sh
    python3 web_focus_assist.py --device /dev/video2 --width 1280 --height 720 --fourcc MJPG --fps 30 --port 8093
"""

import argparse
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, render_template_string
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import fourcc_str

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
    'device': '', 'resolution': '', 'fourcc': '',
    'requested_fps': 0, 'actual_fps': 0, 'error': None,
}

perf = {
    'capture_fps': 0.0,
    'preview_fps': 0.0,
    'focus_score': 0.0,
    'brightness': 0.0,
    'roi_focus_score': 0.0,
    'frame_age_ms': 0.0,
    'jpeg_ms': 0.0,
    'total_frames': 0,
}

preview_cfg = {'width': 960, 'height': 540, 'fps': 15, 'jpeg_quality': 90}
roi_cfg = {'x': 0.3, 'y': 0.3, 'w': 0.4, 'h': 0.4}  # normalized center ROI

_client_count = 0
_client_lock = threading.Lock()
log_buffer = []
LOG_MAX = 100

_snapshot_pending = False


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
    log_msg(f"[CAPTURE] Opening {args.device}...")
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        camera_info['error'] = f"Cannot open {args.device}"
        log_msg(f"[ERROR] {camera_info['error']}")
        return

    fourcc_code = cv2.VideoWriter_fourcc(*args.fourcc)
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

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.005)
            continue
        seq += 1
        win_count += 1
        now = time.monotonic()
        with _frame_lock:
            _latest_frame['frame'] = frame
            _latest_frame['seq'] = seq
            _latest_frame['ts'] = now
        perf['total_frames'] = seq
        if now - win_start >= 1.0:
            perf['capture_fps'] = round(win_count / (now - win_start), 1)
            win_start = now
            win_count = 0


# ---------------------------------------------------------------------------
# MJPEG stream with focus overlay
# ---------------------------------------------------------------------------

def _compute_focus_score(gray, roi=None):
    """Compute Laplacian variance. Higher = sharper."""
    if roi is not None:
        x1, y1, x2, y2 = roi
        gray = gray[y1:y2, x1:x2]
        if gray.size == 0:
            return 0.0
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def generate_mjpeg():
    global _client_count, _snapshot_pending
    with _client_lock:
        _client_count += 1

    pw, ph = preview_cfg['width'], preview_cfg['height']
    quality = preview_cfg['jpeg_quality']
    target_interval = 1.0 / preview_cfg['fps'] if preview_cfg['fps'] > 0 else 0.067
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

            if frame_ts > 0:
                perf['frame_age_ms'] = round((time.monotonic() - frame_ts) * 1000, 1)

            if frame_seq != last_seq:
                h, w = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Full frame focus score
                full_score = _compute_focus_score(gray)
                perf['focus_score'] = round(full_score, 1)
                perf['brightness'] = round(float(np.mean(gray)), 1)

                # ROI focus score
                rx = int(roi_cfg['x'] * w)
                ry = int(roi_cfg['y'] * h)
                rw = int(roi_cfg['w'] * w)
                rh = int(roi_cfg['h'] * h)
                roi = (rx, ry, rx + rw, ry + rh)
                roi_score = _compute_focus_score(gray, roi)
                perf['roi_focus_score'] = round(roi_score, 1)

                # Draw overlay
                vis = frame.copy()

                # ROI rectangle
                cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
                cv2.putText(vis, f"ROI: {roi_score:.1f}", (rx, ry - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Center crosshair
                cx, cy = w // 2, h // 2
                cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)

                # Large focus score
                score_text = f"FOCUS: {full_score:.1f}"
                cv2.putText(vis, score_text, (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
                cv2.putText(vis, score_text, (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 2)

                # Brightness
                bright_text = f"BRIGHT: {perf['brightness']:.0f}"
                cv2.putText(vis, bright_text, (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

                # FPS
                fps_text = f"FPS: {perf['capture_fps']:.0f}"
                cv2.putText(vis, fps_text, (20, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

                # Mode
                mode_text = f"{camera_info['resolution']} {camera_info['fourcc']}"
                cv2.putText(vis, mode_text, (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)

                # Resize for preview
                resized = cv2.resize(vis, (pw, ph))
                enc_t0 = time.monotonic()
                _, jpeg = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
                perf['jpeg_ms'] = round((time.monotonic() - enc_t0) * 1000, 1)
                jpeg_bytes = jpeg.tobytes()

                last_seq = frame_seq
                if jpeg_bytes:
                    with _jpeg_lock:
                        _latest_jpeg['bytes'] = jpeg_bytes
                        _latest_jpeg['seq'] = frame_seq

                # Snapshot
                if _snapshot_pending:
                    _snapshot_pending = False
                    snap_dir = os.path.expanduser("~/q6a_vision_setup/logs/web_snapshots")
                    os.makedirs(snap_dir, exist_ok=True)
                    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_path = os.path.join(snap_dir, f"focus_{ts_str}.jpg")
                    cv2.imwrite(snap_path, frame)
                    log_msg(f"[SNAPSHOT] {snap_path}")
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
<title>Focus Assist</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0a0a12;color:#eee;font-family:'Segoe UI',Arial,sans-serif;display:flex;flex-direction:column;height:100vh}
.top-bar{background:#0d1b2a;padding:8px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px #1b2838;flex-shrink:0}
.top-bar h1{color:#00ff88;font-size:18px}
.top-bar .info{font-size:13px;color:#888}
.content{display:flex;flex:1;overflow:hidden}
.video-area{flex:1;background:#000;display:flex;align-items:center;justify-content:center}
.video-area img{max-width:100%;max-height:100%}
.sidebar{width:300px;background:#0d1b2a;padding:15px;overflow-y:auto;display:flex;flex-direction:column;gap:12px}
.big-score{background:#1b2838;border-radius:12px;padding:20px;text-align:center}
.big-score .label{color:#888;font-size:14px;margin-bottom:5px}
.big-score .number{color:#00ff88;font-size:64px;font-weight:700;line-height:1}
.big-score .sub{color:#aaa;font-size:13px;margin-top:5px}
.roi-score{background:#1b2838;border-radius:8px;padding:12px;text-align:center}
.roi-score .label{color:#888;font-size:12px}
.roi-score .number{color:#00bfff;font-size:36px;font-weight:700}
.section{background:#1b2838;border-radius:8px;padding:12px}
.section h3{color:#00bfff;font-size:12px;margin-bottom:6px;text-transform:uppercase}
.row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.row .label{color:#888}
.row .value{color:#fff;font-weight:600}
.btn{display:block;width:100%;padding:10px;border:none;border-radius:6px;cursor:pointer;font-size:14px;font-weight:600;margin-top:5px}
.btn-green{background:#00ff88;color:#111}
.btn-gray{background:#444;color:#eee}
.btn:hover{opacity:.85}
input[type=range]{width:100%;margin:4px 0}
</style>
</head>
<body>
<div class="top-bar">
  <h1>Focus Assist</h1>
  <div class="info" id="headerInfo">Connecting...</div>
</div>
<div class="content">
  <div class="video-area"><img id="stream" src="/stream"></div>
  <div class="sidebar">
    <div class="big-score">
      <div class="label">FOCUS SCORE</div>
      <div class="number" id="focusScore">-</div>
      <div class="sub">Higher = sharper</div>
    </div>
    <div class="roi-score">
      <div class="label">ROI Focus Score</div>
      <div class="number" id="roiScore">-</div>
    </div>
    <div class="section">
      <h3>Camera</h3>
      <div class="row"><span class="label">Device</span><span class="value" id="camDev">-</span></div>
      <div class="row"><span class="label">Resolution</span><span class="value" id="camRes">-</span></div>
      <div class="row"><span class="label">FOURCC</span><span class="value" id="camFourcc">-</span></div>
      <div class="row"><span class="label">capture_fps</span><span class="value" id="capFps">-</span></div>
      <div class="row"><span class="label">preview_fps</span><span class="value" id="prvFps">-</span></div>
      <div class="row"><span class="label">Brightness</span><span class="value" id="brightness">-</span></div>
      <div class="row"><span class="label">frame_age_ms</span><span class="value" id="frameAge">-</span></div>
    </div>
    <div class="section">
      <h3>ROI Settings</h3>
      <div class="row"><span class="label">X</span><span class="value" id="roiX">0.30</span></div>
      <input type="range" min="0" max="60" value="30" id="roiXSlider" oninput="updateROI()">
      <div class="row"><span class="label">Y</span><span class="value" id="roiY">0.30</span></div>
      <input type="range" min="0" max="60" value="30" id="roiYSlider" oninput="updateROI()">
      <div class="row"><span class="label">W</span><span class="value" id="roiW">0.40</span></div>
      <input type="range" min="10" max="100" value="40" id="roiWSlider" oninput="updateROI()">
      <div class="row"><span class="label">H</span><span class="value" id="roiH">0.40</span></div>
      <input type="range" min="10" max="100" value="40" id="roiHSlider" oninput="updateROI()">
    </div>
    <div class="section">
      <button class="btn btn-green" onclick="doSnapshot()">Save Frame</button>
      <div id="snapResult" style="font-size:11px;color:#aaa;margin-top:5px;text-align:center;"></div>
    </div>
    <div class="section">
      <h3>Logs</h3>
      <div id="logBox" style="background:#050510;color:#0f0;font-family:monospace;font-size:10px;padding:6px;border-radius:4px;max-height:120px;overflow-y:auto;white-space:pre-wrap;"></div>
    </div>
  </div>
</div>
<script>
function poll(){
  fetch('/api/status').then(r=>r.json()).then(d=>{
    document.getElementById('headerInfo').textContent=
      d.camera.device+' | '+d.camera.resolution+' | '+d.camera.fourcc+' | cap='+d.perf.capture_fps+'fps';
    document.getElementById('focusScore').textContent=d.perf.focus_score;
    document.getElementById('roiScore').textContent=d.perf.roi_focus_score;
    document.getElementById('camDev').textContent=d.camera.device;
    document.getElementById('camRes').textContent=d.camera.resolution;
    document.getElementById('camFourcc').textContent=d.camera.fourcc;
    document.getElementById('capFps').textContent=d.perf.capture_fps;
    document.getElementById('prvFps').textContent=d.perf.preview_fps;
    document.getElementById('brightness').textContent=d.perf.brightness;
    document.getElementById('frameAge').textContent=d.perf.frame_age_ms;
    // Color code focus score
    let fs=d.perf.focus_score;
    let fsEl=document.getElementById('focusScore');
    fsEl.style.color=fs>100?'#00ff88':fs>30?'#ff6600':'#ff4444';
  }).catch(()=>{});
}
function updateROI(){
  let rx=document.getElementById('roiXSlider').value/100;
  let ry=document.getElementById('roiYSlider').value/100;
  let rw=document.getElementById('roiWSlider').value/100;
  let rh=document.getElementById('roiHSlider').value/100;
  document.getElementById('roiX').textContent=rx.toFixed(2);
  document.getElementById('roiY').textContent=ry.toFixed(2);
  document.getElementById('roiW').textContent=rw.toFixed(2);
  document.getElementById('roiH').textContent=rh.toFixed(2);
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({roi_x:rx,roi_y:ry,roi_w:rw,roi_h:rh})});
}
function doSnapshot(){
  fetch('/api/snapshot',{method:'POST'}).then(r=>r.json()).then(d=>{
    document.getElementById('snapResult').textContent=d.message;
  });
}
function refreshLogs(){
  fetch('/api/logs').then(r=>r.json()).then(d=>{
    document.getElementById('logBox').textContent=d.logs.join('\n');
    document.getElementById('logBox').scrollTop=99999;
  });
}
setInterval(poll,300);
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
        'roi': dict(roi_cfg),
    })


@app.route('/api/config', methods=['POST'])
def api_config():
    global roi_cfg
    data = request.get_json(force=True)
    if 'roi_x' in data:
        roi_cfg['x'] = float(data['roi_x'])
    if 'roi_y' in data:
        roi_cfg['y'] = float(data['roi_y'])
    if 'roi_w' in data:
        roi_cfg['w'] = float(data['roi_w'])
    if 'roi_h' in data:
        roi_cfg['h'] = float(data['roi_h'])
    return jsonify({'ok': True, 'roi': dict(roi_cfg)})


@app.route('/api/snapshot', methods=['POST'])
def api_snapshot():
    global _snapshot_pending
    _snapshot_pending = True
    return jsonify({'ok': True, 'message': 'Snapshot queued'})


@app.route('/api/logs')
def api_logs():
    return jsonify({'logs': list(log_buffer)})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Focus Assist WebView")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--preview-width", type=int, default=960)
    parser.add_argument("--preview-height", type=int, default=540)
    parser.add_argument("--preview-fps", type=int, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    args = parser.parse_args()

    preview_cfg['width'] = args.preview_width
    preview_cfg['height'] = args.preview_height
    preview_cfg['fps'] = args.preview_fps
    preview_cfg['jpeg_quality'] = args.jpeg_quality

    log_msg(f"[START] Focus Assist")
    log_msg(f"[START] http://{args.host}:{args.port}/")
    log_msg(f"[START] {args.device} {args.width}x{args.height} {args.fourcc} {args.fps}fps")

    threading.Thread(target=capture_thread_fn, args=(args,), daemon=True, name="capture").start()

    time.sleep(2)
    if camera_info['error']:
        log_msg(f"[WARNING] {camera_info['error']}")

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
