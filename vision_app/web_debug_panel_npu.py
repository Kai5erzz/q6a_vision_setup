#!/usr/bin/env python3
"""
Q6A NPU Web Debug Panel - YOLO NPU Inference Dashboard

Multi-threaded web interface for NPU-accelerated YOLO detection.
Uses venv_qai238 + qai_appbuilder 2.38.0 + QAIRT SDK.

Usage:
    source ~/q6a_vision_setup/npu/venv_qai238/bin/activate
    source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh
    python3 web_debug_panel_npu.py --port 8082 --low-latency --person-only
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

# Add vision_app to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import open_camera

# Serial support (optional)
try:
    import serial as pyserial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
_latest_raw = {'frame': None, 'seq': 0}
_raw_lock = threading.Lock()

_latest_overlay = {'frame': None, 'seq': 0}
_overlay_lock = threading.Lock()

_latest_jpeg = {'bytes': None, 'seq': 0}
_jpeg_lock = threading.Lock()

target_state = {
    'cx': 0.0, 'cy': 0.0,
    'err_x': 0.0, 'err_y': 0.0,
    'confidence': 0.0, 'status': 'LOST',
    'bbox': [0, 0, 0, 0],
    'class_name': '', 'class_id': -1,
}
_target_lock = threading.Lock()

camera_state = {
    'device': 'Unknown', 'device_name': '',
    'resolution': '0x0', 'fourcc': 'MJPG',
    'actual_fps': 0, 'error': None,
}

profile_state = {
    'name': '', 'use_case': '', 'expected_fps': 0,
}

perf_state = {
    'capture_fps': 0.0,
    'npu_fps': 0.0,
    'infer_ms': 0.0,
    'stream_fps': 0.0,
    'jpeg_ms': 0.0,
    'detection_count': 0,
}

serial_state = {
    'serial_ok': False, 'serial_port': '', 'send_rate': 0,
}

_client_count = 0
_client_lock = threading.Lock()

log_buffer = []
LOG_MAX = 200

preview_cfg = {'width': 640, 'height': 360, 'fps': 15, 'jpeg_quality': 65}

_detector = None
_detector_lock = threading.Lock()


def log_msg(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    log_buffer.append(line)
    if len(log_buffer) > LOG_MAX:
        log_buffer.pop(0)
    print(line)


# ---------------------------------------------------------------------------
# Thread 1: Capture
# ---------------------------------------------------------------------------

def capture_thread_fn(args):
    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc,
        width=args.width, height=args.height, fps=args.fps)

    if cap is None:
        camera_state['error'] = 'Failed to open camera'
        log_msg("[ERROR] Failed to open camera")
        return

    if args.capture_buffer_size > 0:
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, args.capture_buffer_size)
        except Exception:
            pass

    camera_state['device'] = dev_path or 'Unknown'
    camera_state['device_name'] = dev_name or ''
    camera_state['resolution'] = f"{w}x{h}"
    camera_state['fourcc'] = args.fourcc
    camera_state['actual_fps'] = fps
    camera_state['error'] = None
    log_msg(f"[CAMERA] {dev_path}: {dev_name} ({w}x{h}@{fps:.0f})")

    seq = 0
    win_start = time.monotonic()
    win_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            log_msg(f"[ERROR] Capture failed at seq={seq}")
            time.sleep(0.05)
            continue
        seq += 1
        win_count += 1
        with _raw_lock:
            _latest_raw['frame'] = frame
            _latest_raw['seq'] = seq
        now = time.monotonic()
        if now - win_start >= 1.0:
            perf_state['capture_fps'] = round(win_count / (now - win_start), 1)
            win_start = now
            win_count = 0


# ---------------------------------------------------------------------------
# Thread 2: NPU Detect
# ---------------------------------------------------------------------------

def detect_thread_fn(args):
    from npu_yolo_detector import YoloNpuDetector

    global _detector
    log_msg("[NPU] Initializing YoloNpuDetector...")
    _detector = YoloNpuDetector(
        person_only=args.person_only,
        conf=args.conf, iou=args.iou,
        target_select=args.target_select)

    if _detector.error:
        log_msg(f"[NPU ERROR] {_detector.error}")
        return

    log_msg(f"[NPU] Detector ready: {_detector.name}")

    win_start = time.monotonic()
    win_count = 0
    last_seq_seen = 0

    while True:
        with _raw_lock:
            raw = _latest_raw['frame']
            raw_seq = _latest_raw['seq']

        if raw is None:
            time.sleep(0.01)
            continue
        if raw_seq == last_seq_seen:
            time.sleep(0.002)
            continue
        last_seq_seen = raw_seq

        h, w = raw.shape[:2]

        with _detector_lock:
            det_inst = _detector
        result = det_inst.detect(raw)
        infer_ms = result['infer_ms']

        # Update target state
        with _target_lock:
            target_state['cx'] = round(result['cx'], 1)
            target_state['cy'] = round(result['cy'], 1)
            target_state['err_x'] = round(result['err_x'], 1)
            target_state['err_y'] = round(result['err_y'], 1)
            target_state['confidence'] = result['confidence']
            target_state['status'] = result['status']
            target_state['bbox'] = result['bbox']
            target_state['class_name'] = result['class_name']
            target_state['class_id'] = result['class_id']

        perf_state['detection_count'] = len(result['detections'])

        # Draw overlay
        vis = raw.copy()
        cv2.drawMarker(vis, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)

        for d in result['detections']:
            x1, y1, x2, y2 = d['bbox']
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 1)
            label = f"{d['class_name']} {d['confidence']:.2f}"
            cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

        if result['status'] == 'OK':
            x1, y1, x2, y2 = result['bbox']
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.drawMarker(vis, (int(result['cx']), int(result['cy'])), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            label = f"TARGET {result['class_name']} {result['confidence']:.2f}"
            cv2.putText(vis, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(vis, "TARGET LOST", (w // 2 - 100, h // 2 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        cap_fps = perf_state.get('capture_fps', 0)
        npu_fps = perf_state.get('npu_fps', 0)
        info = [
            f"NPU YOLO | infer={infer_ms:.1f}ms | npu_fps={npu_fps:.1f}",
            f"err_x={result['err_x']:.1f} err_y={result['err_y']:.1f} conf={result['confidence']:.3f}",
            f"status={result['status']} | cap_fps={cap_fps:.1f} | det={len(result['detections'])}",
        ]
        for i, line in enumerate(info):
            cv2.putText(vis, line, (10, 25 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        with _overlay_lock:
            _latest_overlay['frame'] = vis
            _latest_overlay['seq'] = raw_seq

        # Perf
        win_count += 1
        now = time.monotonic()
        if now - win_start >= 1.0:
            perf_state['npu_fps'] = round(win_count / (now - win_start), 1)
            perf_state['infer_ms'] = round(infer_ms, 1)
            win_start = now
            win_count = 0


# ---------------------------------------------------------------------------
# Thread 3: Serial
# ---------------------------------------------------------------------------

def serial_thread_fn(args):
    if not args.serial:
        return
    if not HAS_SERIAL:
        log_msg("[WARNING] pyserial not installed, serial disabled")
        return

    serial_state['serial_port'] = args.serial
    serial_state['send_rate'] = args.send_rate

    try:
        ser = pyserial.Serial(args.serial, args.baud, timeout=0.1)
        serial_state['serial_ok'] = True
        log_msg(f"[SERIAL] {args.serial} @ {args.baud} baud, {args.send_rate} Hz")
    except Exception as e:
        log_msg(f"[WARNING] Serial open failed: {e}")
        return

    vt_seq = 0
    send_interval = 1.0 / args.send_rate if args.send_rate > 0 else 0.0

    while True:
        t0 = time.monotonic()
        with _target_lock:
            cx, cy = target_state['cx'], target_state['cy']
            ex, ey = target_state['err_x'], target_state['err_y']
            conf, status = target_state['confidence'], target_state['status']

        payload = f"VT,{vt_seq},{cx:.1f},{cy:.1f},{ex:.1f},{ey:.1f},{conf:.3f},{status}"
        xor_val = 0
        for ch in payload:
            xor_val ^= ord(ch)
        vt_line = f"${payload},{xor_val:02X}\n"
        try:
            ser.write(vt_line.encode('ascii'))
            serial_state['serial_ok'] = True
        except Exception as e:
            serial_state['serial_ok'] = False
        vt_seq = (vt_seq + 1) & 0xFFFF
        elapsed = time.monotonic() - t0
        sleep_t = send_interval - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)


# ---------------------------------------------------------------------------
# MJPEG stream
# ---------------------------------------------------------------------------

def _encode_preview_jpeg(frame, quality, pw, ph):
    if frame is None:
        return None
    resized = cv2.resize(frame, (pw, ph))
    t0 = time.monotonic()
    _, jpeg = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    perf_state['jpeg_ms'] = round((time.monotonic() - t0) * 1000, 1)
    return jpeg.tobytes()


def generate_mjpeg():
    global _client_count
    with _client_lock:
        _client_count += 1
    pw, ph = preview_cfg['width'], preview_cfg['height']
    quality = preview_cfg['jpeg_quality']
    target_interval = 1.0 / preview_cfg['fps'] if preview_cfg['fps'] > 0 else 0.033
    last_seq = 0
    stream_count = 0
    win_start = time.monotonic()
    try:
        while True:
            t0 = time.monotonic()
            with _overlay_lock:
                overlay = _latest_overlay['frame']
                overlay_seq = _latest_overlay['seq']
            if overlay is None:
                time.sleep(0.02)
                continue
            if overlay_seq != last_seq:
                jpeg_bytes = _encode_preview_jpeg(overlay, quality, pw, ph)
                last_seq = overlay_seq
                if jpeg_bytes:
                    with _jpeg_lock:
                        _latest_jpeg['bytes'] = jpeg_bytes
                        _latest_jpeg['seq'] = overlay_seq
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
                perf_state['stream_fps'] = round(stream_count / (now - win_start), 1)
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
<title>Q6A NPU YOLO Debug Panel</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0a0a12;color:#eee;font-family:'Segoe UI',Arial,sans-serif}
.header{background:#0d1b2a;padding:12px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px:#1b2838}
.header h1{color:#00ff88;font-size:20px}
.header .badge{background:#ff6600;color:#fff;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:700}
.header .status{font-size:13px;color:#888}
.main{display:grid;grid-template-columns:1fr 360px;gap:0;min-height:calc(100vh - 52px)}
.video-area{position:relative;background:#000;display:flex;align-items:center;justify-content:center}
.video-area img{max-width:100%;max-height:calc(100vh - 52px)}
.sidebar{background:#0d1b2a;padding:15px;overflow-y:auto;max-height:calc(100vh - 52px)}
.section{margin-bottom:12px;background:#1b2838;border-radius:8px;padding:12px}
.section h3{color:#00ff88;font-size:12px;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px}
.row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.row .label{color:#888}
.row .value{color:#fff;font-weight:600}
.row .value.ok{color:#00ff88}
.row .value.lost{color:#ff4444}
.row .value.npu{color:#ff6600}
.btn{display:inline-block;padding:5px 12px;border:none;border-radius:4px;cursor:pointer;font-size:11px;font-weight:600;margin:2px}
.btn-green{background:#00ff88;color:#111}
.btn-gray{background:#444;color:#eee}
.btn:hover{opacity:.85}
</style>
</head>
<body>
<div class="header">
  <h1>Q6A NPU YOLO</h1>
  <span class="badge">NPU</span>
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
      <div class="row"><span class="label">FPS</span><span class="value" id="camFps">-</span></div>
    </div>
    <div class="section" id="profileSection" style="display:none">
      <h3>Profile</h3>
      <div class="row"><span class="label">name</span><span class="value npu" id="pName">-</span></div>
      <div class="row"><span class="label">use_case</span><span class="value" id="pUseCase">-</span></div>
      <div class="row"><span class="label">expected_fps</span><span class="value" id="pExpFps">-</span></div>
    </div>
    <div class="section">
      <h3>NPU YOLO</h3>
      <div class="row"><span class="label">engine</span><span class="value npu">QAI AppBuilder HTP</span></div>
      <div class="row"><span class="label">infer_ms</span><span class="value npu" id="nInfer">-</span></div>
      <div class="row"><span class="label">npu_fps</span><span class="value npu" id="nFps">-</span></div>
      <div class="row"><span class="label">detections</span><span class="value" id="nDetCount">-</span></div>
      <div class="row"><span class="label">class</span><span class="value" id="nClass">-</span></div>
    </div>
    <div class="section">
      <h3>Performance</h3>
      <div class="row"><span class="label">capture_fps</span><span class="value" id="pCapFps">-</span></div>
      <div class="row"><span class="label">npu_fps</span><span class="value" id="pNpuFps">-</span></div>
      <div class="row"><span class="label">stream_fps</span><span class="value" id="pStrFps">-</span></div>
      <div class="row"><span class="label">infer_ms</span><span class="value" id="pInferMs">-</span></div>
      <div class="row"><span class="label">jpeg_ms</span><span class="value" id="pJpegMs">-</span></div>
      <div class="row"><span class="label">preview</span><span class="value" id="pPreview">-</span></div>
      <div class="row"><span class="label">clients</span><span class="value" id="pClients">-</span></div>
    </div>
    <div class="section">
      <h3>Vision Target</h3>
      <div class="row"><span class="label">cx</span><span class="value" id="tCx">-</span></div>
      <div class="row"><span class="label">cy</span><span class="value" id="tCy">-</span></div>
      <div class="row"><span class="label">err_x</span><span class="value" id="tEx">-</span></div>
      <div class="row"><span class="label">err_y</span><span class="value" id="tEy">-</span></div>
      <div class="row"><span class="label">confidence</span><span class="value" id="tConf">-</span></div>
      <div class="row"><span class="label">status</span><span class="value" id="tStatus">-</span></div>
      <div class="row"><span class="label">class</span><span class="value" id="tClass">-</span></div>
    </div>
    <div class="section">
      <h3>Serial</h3>
      <div class="row"><span class="label">serial_ok</span><span class="value" id="sOk">-</span></div>
      <div class="row"><span class="label">port</span><span class="value" id="sPort">-</span></div>
      <div class="row"><span class="label">send_rate</span><span class="value" id="sRate">-</span></div>
    </div>
    <div class="section">
      <h3>Actions</h3>
      <button class="btn btn-green" onclick="doSnapshot()">Snapshot</button>
      <span id="actionResult" style="font-size:11px;color:#aaa;margin-left:8px;"></span>
    </div>
    <div class="section">
      <h3>Logs <button class="btn btn-gray" onclick="refreshLogs()">Refresh</button></h3>
      <div id="logBox" style="background:#050510;color:#0f0;font-family:monospace;font-size:10px;padding:6px;border-radius:4px;max-height:150px;overflow-y:auto;white-space:pre-wrap;"></div>
    </div>
  </div>
</div>
<script>
function poll(){
  fetch('/api/status').then(r=>r.json()).then(d=>{
    document.getElementById('headerStatus').textContent=`${d.camera.device} | ${d.camera.resolution} | cap=${d.perf.capture_fps} npu=${d.perf.npu_fps}`;
    document.getElementById('camDev').textContent=d.camera.device;
    document.getElementById('camRes').textContent=d.camera.resolution;
    document.getElementById('camFourcc').textContent=d.camera.fourcc;
    document.getElementById('camFps').textContent=d.camera.actual_fps;
    document.getElementById('nInfer').textContent=d.perf.infer_ms;
    document.getElementById('nFps').textContent=d.perf.npu_fps;
    document.getElementById('nDetCount').textContent=d.perf.detection_count;
    document.getElementById('nClass').textContent=d.target.class_name||'-';
    document.getElementById('pCapFps').textContent=d.perf.capture_fps;
    document.getElementById('pNpuFps').textContent=d.perf.npu_fps;
    document.getElementById('pStrFps').textContent=d.perf.stream_fps;
    document.getElementById('pInferMs').textContent=d.perf.infer_ms;
    document.getElementById('pJpegMs').textContent=d.perf.jpeg_ms;
    document.getElementById('pPreview').textContent=d.preview.width+'x'+d.preview.height+'@'+d.preview.fps;
    document.getElementById('pClients').textContent=d.preview.client_count;
    document.getElementById('tCx').textContent=d.target.cx;
    document.getElementById('tCy').textContent=d.target.cy;
    document.getElementById('tEx').textContent=d.target.err_x;
    document.getElementById('tEy').textContent=d.target.err_y;
    document.getElementById('tConf').textContent=d.target.confidence;
    let st=document.getElementById('tStatus');
    st.textContent=d.target.status;
    st.className='value '+(d.target.status==='OK'?'ok':'lost');
    document.getElementById('tClass').textContent=d.target.class_name||'-';
    let sk=document.getElementById('sOk');
    sk.textContent=d.serial.serial_ok?'True':'False';
    sk.className='value '+(d.serial.serial_ok?'ok':'lost');
    document.getElementById('sPort').textContent=d.serial.serial_port||'none';
    document.getElementById('sRate').textContent=d.serial.send_rate;
    if(d.profile&&d.profile.name){
      document.getElementById('profileSection').style.display='';
      document.getElementById('pName').textContent=d.profile.name;
      document.getElementById('pUseCase').textContent=d.profile.use_case||'-';
      document.getElementById('pExpFps').textContent=d.profile.expected_fps||'-';
    }
  }).catch(()=>{});
}
function doSnapshot(){fetch('/api/snapshot',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.message;});}
function refreshLogs(){fetch('/api/logs').then(r=>r.json()).then(d=>{document.getElementById('logBox').textContent=d.logs.join('\n');document.getElementById('logBox').scrollTop=99999;});}
setInterval(poll,500);setInterval(refreshLogs,3000);poll();refreshLogs();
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
        'camera': dict(camera_state),
        'target': dict(target_state),
        'perf': dict(perf_state),
        'serial': dict(serial_state),
        'preview': {**preview_cfg, 'client_count': cc, 'stream_fps': perf_state.get('stream_fps', 0)},
        'profile': dict(profile_state),
    })


@app.route('/api/target')
def api_target():
    return jsonify(dict(target_state))


@app.route('/api/snapshot', methods=['POST'])
def api_snapshot():
    snap_dir = os.path.expanduser("~/q6a_vision_setup/logs/web_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with _overlay_lock:
        overlay = _latest_overlay['frame']
    if overlay is None:
        return jsonify({'ok': False, 'message': 'No frame'})
    filename = f"npu_{ts}.jpg"
    filepath = os.path.join(snap_dir, filename)
    cv2.imwrite(filepath, overlay)
    log_msg(f"[SNAPSHOT] {filepath}")
    return jsonify({'ok': True, 'message': f'Saved: {filename}', 'path': filepath})


@app.route('/api/config', methods=['POST'])
def api_config():
    data = request.get_json(force=True)
    # Runtime config changes (conf/iou)
    with _detector_lock:
        if _detector and hasattr(_detector, 'conf'):
            if 'conf' in data:
                _detector.conf = float(data['conf'])
            if 'iou' in data:
                _detector.iou = float(data['iou'])
    return jsonify({'ok': True})


@app.route('/api/logs')
def api_logs():
    return jsonify({'logs': list(log_buffer)})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Q6A NPU YOLO Web Debug Panel")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--device", default=None)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--preview-width", type=int, default=640)
    parser.add_argument("--preview-height", type=int, default=360)
    parser.add_argument("--preview-fps", type=int, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=65)
    parser.add_argument("--low-latency", action="store_true")
    parser.add_argument("--person-only", action="store_true", default=True)
    parser.add_argument("--all-classes", dest="person_only", action="store_false")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--target-select", default="largest", choices=["largest", "center"])
    parser.add_argument("--serial", default=None)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--send-rate", type=float, default=30.0)
    parser.add_argument("--capture-buffer-size", type=int, default=1)
    parser.add_argument("--profile-name", default="", help="Camera profile name for display")
    parser.add_argument("--profile-use-case", default="", help="Profile use case description")
    parser.add_argument("--profile-expected-fps", type=int, default=0, help="Expected capture FPS")
    args = parser.parse_args()

    if args.low_latency:
        args.preview_width = 640
        args.preview_height = 360
        args.preview_fps = 15
        args.jpeg_quality = 65

    preview_cfg['width'] = args.preview_width
    preview_cfg['height'] = args.preview_height
    preview_cfg['fps'] = args.preview_fps
    preview_cfg['jpeg_quality'] = args.jpeg_quality

    log_msg("[START] Q6A NPU YOLO Web Debug Panel")
    log_msg(f"[START] http://{args.host}:{args.port}/")
    log_msg(f"[START] person_only={args.person_only} conf={args.conf} iou={args.iou}")

    profile_state['name'] = args.profile_name
    profile_state['use_case'] = args.profile_use_case
    profile_state['expected_fps'] = args.profile_expected_fps
    if args.profile_name:
        log_msg(f"[PROFILE] {args.profile_name} ({args.profile_use_case})")

    threading.Thread(target=capture_thread_fn, args=(args,), daemon=True, name="capture").start()
    threading.Thread(target=detect_thread_fn, args=(args,), daemon=True, name="detect").start()
    threading.Thread(target=serial_thread_fn, args=(args,), daemon=True, name="serial").start()

    time.sleep(3)
    if camera_state['error']:
        log_msg(f"[WARNING] {camera_state['error']}")

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
