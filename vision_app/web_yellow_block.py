#!/usr/bin/env python3
"""
Q6A Yellow Block Detector - Web Panel

Multi-threaded Flask application for yellow block detection:
  - capture_thread: reads raw frames from camera at full FPS
  - detect_thread: runs YellowBlockDetector, draws overlays
  - MJPEG generator: streams preview at reduced resolution/FPS

Usage:
    python3 web_yellow_block.py --host 0.0.0.0 --port 8094
    python3 web_yellow_block.py --port 8094 --width 1280 --height 720 --fps 60
"""

import argparse
import os
import sys
import threading
import time
from datetime import datetime

try:
    import cv2
    import numpy as np
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e}")
    print("Activate the venv first: source ~/q6a_vision_setup/venv/bin/activate")
    sys.exit(1)

from flask import Flask, Response, jsonify, request, render_template_string
from flask_cors import CORS

# Shared modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import auto_detect_camera, fourcc_str, open_camera, _probe_device_name
from detectors import YellowBlockDetector, draw_yellow_overlay

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Shared state — protected by lightweight locks
# ---------------------------------------------------------------------------

_latest_raw = {'frame': None, 'seq': 0}
_raw_lock = threading.Lock()

_latest_overlay = {'frame': None, 'mask': None, 'seq': 0}
_overlay_lock = threading.Lock()

_latest_jpeg = {'bytes': None, 'seq': 0}
_jpeg_lock = threading.Lock()

# Vision target
target_state = {
    'cx': 0.0, 'cy': 0.0,
    'err_x': 0.0, 'err_y': 0.0,
    'confidence': 0.0, 'status': 'LOST',
    'bbox': [0, 0, 0, 0],
    'area': 0.0, 'mask_area': 0,
    'detect_ms': 0.0,
}
_target_lock = threading.Lock()

# Camera info
camera_state = {
    'device': 'Unknown', 'device_name': '',
    'resolution': '0x0', 'fourcc': 'MJPG',
    'actual_fps': 0, 'error': None,
}

# Performance counters
perf_state = {
    'capture_fps': 0.0,
    'detect_fps': 0.0,
    'detect_ms': 0.0,
    'stream_fps': 0.0,
    'jpeg_ms': 0.0,
    'read_ms': 0.0,
    'read_ms_max': 0.0,
}

# Detector config (mutable via API)
detector_config = {
    'h_min': YellowBlockDetector.DEFAULT_H_MIN,
    'h_max': YellowBlockDetector.DEFAULT_H_MAX,
    's_min': YellowBlockDetector.DEFAULT_S_MIN,
    'v_min': YellowBlockDetector.DEFAULT_V_MIN,
    'min_area': YellowBlockDetector.DEFAULT_MIN_AREA,
    'max_area': YellowBlockDetector.DEFAULT_MAX_AREA,
    'morph_kernel': YellowBlockDetector.DEFAULT_MORPH_KERNEL,
    'target_select': 'largest',
}

# Detector instance
_detector = None
_detector_lock = threading.Lock()

# Snapshot state
snapshot_state = {
    'last_snapshot': '',
    'snapshot_dir': os.path.expanduser(
        "~/q6a_vision_setup/logs/yellow_block_snapshots"),
}

# Client counter
_client_count = 0
_client_lock = threading.Lock()

# Log buffer
log_buffer = []
LOG_MAX = 200

# Preview config
preview_cfg = {
    'width': 640, 'height': 360,
    'fps': 15, 'jpeg_quality': 70,
}


def log_msg(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    log_buffer.append(line)
    if len(log_buffer) > LOG_MAX:
        log_buffer.pop(0)
    print(line)


# ---------------------------------------------------------------------------
# Thread 1: Capture — reads raw frames at camera FPS
# ---------------------------------------------------------------------------

def capture_thread_fn(args):
    global _detector

    # Auto-detect device if not specified
    dev_path = args.device
    dev_name = ""
    if dev_path is None:
        from camera_utils import auto_detect_camera
        dev_path, dev_name = auto_detect_camera(
            fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
        if dev_path is None:
            camera_state['error'] = 'No camera found'
            log_msg("[ERROR] No camera found. Use --device to specify.")
            return

    # Open with V4L2 backend for high-FPS capture
    cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
    if not cap.isOpened():
        camera_state['error'] = f'Cannot open {dev_path}'
        log_msg(f"[ERROR] Cannot open {dev_path}")
        return

    # Set format for high-FPS
    fourcc_code = cv2.VideoWriter_fourcc(*args.fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    # Minimise camera buffer for lowest latency
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    # Read actual settings
    actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if not dev_name:
        dev_name = _probe_device_name(dev_path)

    camera_state['device'] = dev_path
    camera_state['device_name'] = dev_name
    camera_state['resolution'] = f"{w}x{h}"
    camera_state['fourcc'] = actual_fourcc
    camera_state['actual_fps'] = fps
    camera_state['error'] = None
    log_msg(f"[CAMERA] {dev_path}: {dev_name} ({w}x{h} {actual_fourcc} {fps:.0f}fps)")

    # Create initial detector
    with _detector_lock:
        _detector = YellowBlockDetector(**{
            k: v for k, v in detector_config.items()
        })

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

        with _raw_lock:
            _latest_raw['frame'] = frame
            _latest_raw['seq'] = seq

        perf_state['read_ms'] = round(read_ms, 2)

        now = time.monotonic()
        elapsed = now - win_start
        if elapsed >= 1.0:
            perf_state['capture_fps'] = round(win_count / elapsed, 1)
            if read_times:
                perf_state['read_ms_max'] = round(max(read_times), 2)
            win_start = now
            win_count = 0
            read_times = []


# ---------------------------------------------------------------------------
# Thread 2: Detect — runs YellowBlockDetector on latest raw frame
# ---------------------------------------------------------------------------

def detect_thread_fn(args):
    det_interval = 1.0 / args.detect_fps if args.detect_fps > 0 else 0.0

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

        # Run detection
        with _detector_lock:
            det_inst = _detector

        det_t0 = time.monotonic()
        if det_inst:
            detections = det_inst.detect(raw)
        else:
            detections = []
        detect_ms = (time.monotonic() - det_t0) * 1000.0

        # Extract result
        if detections:
            result = detections[0]
        else:
            h, w = raw.shape[:2]
            result = {
                'status': 'LOST',
                'cx': w / 2.0, 'cy': h / 2.0,
                'err_x': 0.0, 'err_y': 0.0,
                'confidence': 0.0,
                'bbox': [0, 0, 0, 0],
                'area': 0.0, 'mask_area': 0,
                'detect_ms': round(detect_ms, 2),
            }

        # Update target state
        with _target_lock:
            target_state['cx'] = result['cx']
            target_state['cy'] = result['cy']
            target_state['err_x'] = result['err_x']
            target_state['err_y'] = result['err_y']
            target_state['confidence'] = result['confidence']
            target_state['status'] = result['status']
            target_state['bbox'] = result['bbox']
            target_state['area'] = result.get('area', 0)
            target_state['mask_area'] = result.get('mask_area', 0)
            target_state['detect_ms'] = result.get('detect_ms', round(detect_ms, 2))

        # Draw overlay
        vis = draw_yellow_overlay(raw, result)

        # Get mask
        mask_frame = det_inst.last_mask if det_inst else None

        with _overlay_lock:
            _latest_overlay['frame'] = vis
            _latest_overlay['mask'] = mask_frame
            _latest_overlay['seq'] = raw_seq

        # Perf stats
        win_count += 1
        now = time.monotonic()
        elapsed = now - win_start
        if elapsed >= 1.0:
            perf_state['detect_fps'] = round(win_count / elapsed, 1)
            perf_state['detect_ms'] = round(detect_ms, 1)
            win_start = now
            win_count = 0

        # Rate limit
        elapsed_det = time.monotonic() - det_t0
        sleep_time = det_interval - elapsed_det
        if sleep_time > 0:
            time.sleep(sleep_time)


# ---------------------------------------------------------------------------
# MJPEG stream generator
# ---------------------------------------------------------------------------

def _encode_preview_jpeg(overlay_frame, quality, pw, ph):
    if overlay_frame is None:
        return None
    resized = cv2.resize(overlay_frame, (pw, ph))
    t0 = time.monotonic()
    _, jpeg = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    jpeg_ms = (time.monotonic() - t0) * 1000.0
    perf_state['jpeg_ms'] = round(jpeg_ms, 1)
    return jpeg.tobytes()


def generate_mjpeg(overlay_key='frame'):
    """Yield MJPEG frames. overlay_key: 'frame' for overlay, 'mask' for mask."""
    global _client_count
    with _client_lock:
        _client_count += 1

    pw = preview_cfg['width']
    ph = preview_cfg['height']
    quality = preview_cfg['jpeg_quality']
    target_interval = 1.0 / preview_cfg['fps'] if preview_cfg['fps'] > 0 else 0.033
    last_seq_seen = 0
    stream_count = 0
    win_start = time.monotonic()

    try:
        while True:
            t0 = time.monotonic()

            with _overlay_lock:
                overlay = _latest_overlay[overlay_key]
                overlay_seq = _latest_overlay['seq']

            if overlay is None:
                time.sleep(0.02)
                continue

            if overlay_seq != last_seq_seen:
                # For mask, convert single-channel to 3-channel
                if overlay_key == 'mask' and len(overlay.shape) == 2:
                    overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
                jpeg_bytes = _encode_preview_jpeg(overlay, quality, pw, ph)
                last_seq_seen = overlay_seq
                if jpeg_bytes is not None:
                    with _jpeg_lock:
                        _latest_jpeg['bytes'] = jpeg_bytes
                        _latest_jpeg['seq'] = overlay_seq
            else:
                with _jpeg_lock:
                    jpeg_bytes = _latest_jpeg['bytes']

            if jpeg_bytes is None:
                time.sleep(0.02)
                continue

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')

            stream_count += 1
            now = time.monotonic()
            elapsed_win = now - win_start
            if elapsed_win >= 1.0:
                perf_state['stream_fps'] = round(stream_count / elapsed_win, 1)
                win_start = now
                stream_count = 0

            elapsed = time.monotonic() - t0
            sleep_time = target_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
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
<title>Q6A Yellow Block Detector</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#111;color:#eee;font-family:'Segoe UI',Arial,sans-serif}
.header{background:#1a1a2e;padding:12px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px solid #b8860b}
.header h1{color:#ffd700;font-size:20px}
.header .status{font-size:13px;color:#888}
.main{display:grid;grid-template-columns:1fr 360px;gap:0;min-height:calc(100vh - 52px)}
.video-area{position:relative;background:#000;display:flex;align-items:center;justify-content:center}
.video-area img{max-width:100%;max-height:calc(100vh - 52px)}
.sidebar{background:#1a1a2e;padding:15px;overflow-y:auto;max-height:calc(100vh - 52px)}
.section{margin-bottom:12px;background:#16213e;border-radius:8px;padding:12px}
.section h3{color:#ffd700;font-size:12px;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px}
.row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.row .label{color:#888}
.row .value{color:#fff;font-weight:600}
.row .value.ok{color:#ffd700}
.row .value.lost{color:#ff4444}
.slider-row{margin-bottom:6px}
.slider-row label{display:flex;justify-content:space-between;font-size:11px;color:#aaa;margin-bottom:2px}
.slider-row label span{color:#ffd700;font-weight:600}
input[type="range"]{width:100%;height:5px;-webkit-appearance:none;background:#333;border-radius:3px;outline:none}
input[type="range"]::-webkit-slider-thumb{-webkit-appearance:none;width:12px;height:12px;background:#ffd700;border-radius:50%;cursor:pointer}
.btn{display:inline-block;padding:5px 12px;border:none;border-radius:4px;cursor:pointer;font-size:11px;font-weight:600;margin:2px}
.btn-green{background:#ffd700;color:#111}
.btn-red{background:#ff4444;color:#fff}
.btn-blue{background:#0088ff;color:#fff}
.btn-gray{background:#444;color:#eee}
.btn:hover{opacity:.85}
.log-box{background:#0a0a1a;color:#0f0;font-family:monospace;font-size:10px;padding:6px;border-radius:4px;max-height:160px;overflow-y:auto;white-space:pre-wrap;word-break:break-all}
select{background:#333;color:#eee;border:1px solid #555;padding:3px 6px;border-radius:4px;font-size:12px}
.view-toggle{display:flex;gap:4px;margin-bottom:8px}
.view-toggle .btn{flex:1;text-align:center}
.view-toggle .btn.active{background:#ffd700;color:#111}
</style>
</head>
<body>
<div class="header">
  <h1>Q6A Yellow Block Detector</h1>
  <div class="status" id="headerStatus">Connecting...</div>
</div>
<div class="main">
  <div class="video-area">
    <img id="videoStream" src="/stream" alt="Video Stream">
  </div>
  <div class="sidebar">

    <div class="section">
      <h3>Camera</h3>
      <div class="row"><span class="label">Device</span><span class="value" id="camDevice">-</span></div>
      <div class="row"><span class="label">Resolution</span><span class="value" id="camRes">-</span></div>
      <div class="row"><span class="label">FOURCC</span><span class="value" id="camFourcc">-</span></div>
      <div class="row"><span class="label">Input FPS</span><span class="value" id="camFps">-</span></div>
    </div>

    <div class="section">
      <h3>Yellow Target</h3>
      <div class="row"><span class="label">status</span><span class="value" id="tStatus">-</span></div>
      <div class="row"><span class="label">cx</span><span class="value" id="tCx">-</span></div>
      <div class="row"><span class="label">cy</span><span class="value" id="tCy">-</span></div>
      <div class="row"><span class="label">err_x</span><span class="value" id="tEx">-</span></div>
      <div class="row"><span class="label">err_y</span><span class="value" id="tEy">-</span></div>
      <div class="row"><span class="label">area</span><span class="value" id="tArea">-</span></div>
      <div class="row"><span class="label">confidence</span><span class="value" id="tConf">-</span></div>
      <div class="row"><span class="label">detect_ms</span><span class="value" id="tMs">-</span></div>
    </div>

    <div class="section">
      <h3>Performance</h3>
      <div class="row"><span class="label">capture_fps</span><span class="value" id="pCapFps">-</span></div>
      <div class="row"><span class="label">detect_fps</span><span class="value" id="pDetFps">-</span></div>
      <div class="row"><span class="label">stream_fps</span><span class="value" id="pStrFps">-</span></div>
      <div class="row"><span class="label">detect_ms</span><span class="value" id="pDetMs">-</span></div>
      <div class="row"><span class="label">read_ms</span><span class="value" id="pReadMs">-</span></div>
      <div class="row"><span class="label">read_ms_max</span><span class="value" id="pReadMsMax">-</span></div>
      <div class="row"><span class="label">jpeg_ms</span><span class="value" id="pJpegMs">-</span></div>
      <div class="row"><span class="label">clients</span><span class="value" id="pClients">-</span></div>
    </div>

    <div class="section">
      <h3>View</h3>
      <div class="view-toggle">
        <button class="btn btn-green active" id="btnOverlay" onclick="setView('overlay')">Overlay</button>
        <button class="btn btn-gray" id="btnMask" onclick="setView('mask')">Mask</button>
      </div>
    </div>

    <div class="section">
      <h3>HSV Parameters <button class="btn btn-gray" onclick="resetHSV()">Reset</button></h3>
      <div class="slider-row"><label>h_min <span id="v_h_min">18</span></label><input type="range" min="0" max="179" id="s_h_min" oninput="onHSV()"></div>
      <div class="slider-row"><label>h_max <span id="v_h_max">45</span></label><input type="range" min="0" max="179" id="s_h_max" oninput="onHSV()"></div>
      <div class="slider-row"><label>s_min <span id="v_s_min">60</span></label><input type="range" min="0" max="255" id="s_s_min" oninput="onHSV()"></div>
      <div class="slider-row"><label>v_min <span id="v_v_min">80</span></label><input type="range" min="0" max="255" id="s_v_min" oninput="onHSV()"></div>
      <div class="slider-row"><label>min_area <span id="v_min_area">100</span></label><input type="range" min="10" max="5000" id="s_min_area" oninput="onHSV()"></div>
      <div class="slider-row"><label>max_area <span id="v_max_area">999999</span></label><input type="range" min="1000" max="999999" step="1000" id="s_max_area" oninput="onHSV()"></div>
      <div class="slider-row"><label>target_select</label>
        <select id="s_target_select" onchange="onHSV()">
          <option value="largest">largest</option>
          <option value="center">center</option>
        </select>
      </div>
    </div>

    <div class="section">
      <h3>Actions</h3>
      <button class="btn btn-green" onclick="doSnapshot()">Save Snapshot</button>
      <button class="btn btn-green" onclick="doMaskSnapshot()">Save Mask</button>
      <div id="actionResult" style="font-size:11px;color:#aaa;margin-top:4px;"></div>
    </div>

    <div class="section">
      <h3>Logs <button class="btn btn-gray" onclick="refreshLogs()">Refresh</button></h3>
      <div class="log-box" id="logBox">Loading...</div>
    </div>

  </div>
</div>

<script>
let hsvTimer=null;
let currentView='overlay';

function setView(view){
  currentView=view;
  document.getElementById('videoStream').src=view==='mask'?'/mask':'/stream';
  document.getElementById('btnOverlay').className=view==='overlay'?'btn btn-green active':'btn btn-gray';
  document.getElementById('btnMask').className=view==='mask'?'btn btn-green active':'btn btn-gray';
}

function poll(){
  fetch('/api/status').then(r=>r.json()).then(d=>{
    document.getElementById('headerStatus').textContent=
      `${d.camera.device} | ${d.camera.resolution} | cap=${d.perf.capture_fps} det=${d.perf.detect_fps}`;
    document.getElementById('camDevice').textContent=d.camera.device;
    document.getElementById('camRes').textContent=d.camera.resolution;
    document.getElementById('camFourcc').textContent=d.camera.fourcc;
    document.getElementById('camFps').textContent=d.camera.actual_fps;

    let st=document.getElementById('tStatus');
    st.textContent=d.target.status;
    st.className='value '+(d.target.status==='OK'?'ok':'lost');
    document.getElementById('tCx').textContent=typeof d.target.cx==='number'?d.target.cx.toFixed(1):d.target.cx;
    document.getElementById('tCy').textContent=typeof d.target.cy==='number'?d.target.cy.toFixed(1):d.target.cy;
    document.getElementById('tEx').textContent=typeof d.target.err_x==='number'?d.target.err_x.toFixed(1):d.target.err_x;
    document.getElementById('tEy').textContent=typeof d.target.err_y==='number'?d.target.err_y.toFixed(1):d.target.err_y;
    document.getElementById('tArea').textContent=typeof d.target.area==='number'?d.target.area.toFixed(0):d.target.area;
    document.getElementById('tConf').textContent=d.target.confidence;
    document.getElementById('tMs').textContent=d.target.detect_ms;

    document.getElementById('pCapFps').textContent=d.perf.capture_fps;
    document.getElementById('pDetFps').textContent=d.perf.detect_fps;
    document.getElementById('pStrFps').textContent=d.perf.stream_fps;
    document.getElementById('pDetMs').textContent=d.perf.detect_ms;
    document.getElementById('pReadMs').textContent=d.perf.read_ms||'-';
    document.getElementById('pReadMsMax').textContent=d.perf.read_ms_max||'-';
    document.getElementById('pJpegMs').textContent=d.perf.jpeg_ms;
    document.getElementById('pClients').textContent=d.preview.client_count;
  }).catch(()=>{});
}

function loadConfig(){
  fetch('/api/config').then(r=>r.json()).then(d=>{
    document.getElementById('s_h_min').value=d.h_min;
    document.getElementById('s_h_max').value=d.h_max;
    document.getElementById('s_s_min').value=d.s_min;
    document.getElementById('s_v_min').value=d.v_min;
    document.getElementById('s_min_area').value=d.min_area;
    document.getElementById('s_max_area').value=d.max_area;
    document.getElementById('s_target_select').value=d.target_select||'largest';
    updateLabels();
  });
}

function updateLabels(){
  ['h_min','h_max','s_min','v_min','min_area','max_area'].forEach(k=>{
    document.getElementById('v_'+k).textContent=document.getElementById('s_'+k).value;
  });
}

function onHSV(){
  updateLabels();
  clearTimeout(hsvTimer);
  hsvTimer=setTimeout(sendHSV,300);
}

function sendHSV(){
  let cfg={
    h_min:parseInt(document.getElementById('s_h_min').value),
    h_max:parseInt(document.getElementById('s_h_max').value),
    s_min:parseInt(document.getElementById('s_s_min').value),
    v_min:parseInt(document.getElementById('s_v_min').value),
    min_area:parseInt(document.getElementById('s_min_area').value),
    max_area:parseInt(document.getElementById('s_max_area').value),
    target_select:document.getElementById('s_target_select').value,
  };
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});
}

function resetHSV(){
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({reset:true})}).then(()=>loadConfig());
}

function doSnapshot(){
  fetch('/api/snapshot',{method:'POST'}).then(r=>r.json()).then(d=>{
    document.getElementById('actionResult').textContent=d.message;
  });
}
function doMaskSnapshot(){
  fetch('/api/snapshot',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({type:'mask'})}).then(r=>r.json()).then(d=>{
    document.getElementById('actionResult').textContent=d.message;
  });
}
function refreshLogs(){
  fetch('/api/logs').then(r=>r.json()).then(d=>{
    document.getElementById('logBox').textContent=d.logs.join('\n');
    let lb=document.getElementById('logBox');
    lb.scrollTop=lb.scrollHeight;
  });
}

loadConfig();
setInterval(poll,500);
setInterval(refreshLogs,3000);
refreshLogs();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/stream')
def stream():
    return Response(generate_mjpeg('frame'),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={
                        'Cache-Control': 'no-cache, no-store, must-revalidate',
                        'Pragma': 'no-cache',
                        'Expires': '0',
                        'X-Accel-Buffering': 'no',
                    })


@app.route('/mask')
def mask_stream():
    return Response(generate_mjpeg('mask'),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={
                        'Cache-Control': 'no-cache, no-store, must-revalidate',
                        'Pragma': 'no-cache',
                        'Expires': '0',
                        'X-Accel-Buffering': 'no',
                    })


@app.route('/api/status')
def api_status():
    with _client_lock:
        cc = _client_count
    return jsonify({
        'camera': dict(camera_state),
        'target': dict(target_state),
        'perf': dict(perf_state),
        'detector': {'type': 'yellow_block'},
        'preview': {
            'width': preview_cfg['width'],
            'height': preview_cfg['height'],
            'fps': preview_cfg['fps'],
            'jpeg_quality': preview_cfg['jpeg_quality'],
            'client_count': cc,
            'stream_fps': perf_state.get('stream_fps', 0),
        },
    })


@app.route('/api/target')
def api_target():
    return jsonify(dict(target_state))


@app.route('/api/config', methods=['GET'])
def api_config_get():
    return jsonify(dict(detector_config))


@app.route('/api/config', methods=['POST'])
def api_config_post():
    global _detector
    data = request.get_json(force=True)

    if data.get('reset'):
        detector_config.update({
            'h_min': YellowBlockDetector.DEFAULT_H_MIN,
            'h_max': YellowBlockDetector.DEFAULT_H_MAX,
            's_min': YellowBlockDetector.DEFAULT_S_MIN,
            'v_min': YellowBlockDetector.DEFAULT_V_MIN,
            'min_area': YellowBlockDetector.DEFAULT_MIN_AREA,
            'max_area': YellowBlockDetector.DEFAULT_MAX_AREA,
            'morph_kernel': YellowBlockDetector.DEFAULT_MORPH_KERNEL,
            'target_select': 'largest',
        })
        with _detector_lock:
            if isinstance(_detector, YellowBlockDetector):
                _detector.reset_defaults()
        log_msg("[CONFIG] HSV reset to defaults")
        return jsonify({'ok': True, 'message': 'HSV reset to defaults'})

    allowed_keys = ['h_min', 'h_max', 's_min', 'v_min',
                    'min_area', 'max_area', 'morph_kernel', 'target_select']
    changed = False
    for k in allowed_keys:
        if k in data:
            val = data[k]
            if k != 'target_select':
                val = int(val)
            if detector_config.get(k) != val:
                detector_config[k] = val
                changed = True

    if changed:
        with _detector_lock:
            if isinstance(_detector, YellowBlockDetector):
                _detector.update_hsv(**{k: data[k] for k in allowed_keys if k in data})
        log_msg(f"[CONFIG] HSV updated: { {k: data.get(k) for k in allowed_keys if k in data} }")

    return jsonify({'ok': True})


@app.route('/api/snapshot', methods=['GET', 'POST'])
def api_snapshot():
    snap_dir = snapshot_state['snapshot_dir']
    os.makedirs(snap_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = request.get_json(force=True) if request.is_json else {}
    snap_type = data.get('type', 'frame')

    with _overlay_lock:
        overlay = _latest_overlay['frame']
        mask = _latest_overlay['mask']

    if snap_type == 'mask':
        img = mask
        prefix = "mask"
    else:
        img = overlay
        prefix = "frame"

    if img is None:
        return jsonify({'ok': False, 'message': 'No frame available'})

    # For mask, convert to 3-channel for saving
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    filename = f"{prefix}_{ts}.jpg"
    filepath = os.path.join(snap_dir, filename)
    cv2.imwrite(filepath, img)
    snapshot_state['last_snapshot'] = filepath
    log_msg(f"[SNAPSHOT] Saved {filepath}")

    if request.args.get('download'):
        from flask import send_file
        import io
        _, buf = cv2.imencode('.jpg', img)
        return send_file(io.BytesIO(buf.tobytes()), mimetype='image/jpeg',
                         as_attachment=True, download_name=filename)

    return jsonify({'ok': True, 'message': f'Saved: {filename}', 'path': filepath})


@app.route('/api/logs')
def api_logs():
    return jsonify({'logs': list(log_buffer)})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global preview_cfg

    parser = argparse.ArgumentParser(description="Q6A Yellow Block Detector Web Panel")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument("--device", default=None)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--detect-fps", type=int, default=30,
                        help="Detection loop target FPS")
    parser.add_argument("--preview-width", type=int, default=640)
    parser.add_argument("--preview-height", type=int, default=360)
    parser.add_argument("--preview-fps", type=int, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=70)
    # HSV defaults
    parser.add_argument("--h-min", type=int, default=YellowBlockDetector.DEFAULT_H_MIN)
    parser.add_argument("--h-max", type=int, default=YellowBlockDetector.DEFAULT_H_MAX)
    parser.add_argument("--s-min", type=int, default=YellowBlockDetector.DEFAULT_S_MIN)
    parser.add_argument("--v-min", type=int, default=YellowBlockDetector.DEFAULT_V_MIN)
    parser.add_argument("--min-area", type=int, default=YellowBlockDetector.DEFAULT_MIN_AREA)
    parser.add_argument("--max-area", type=int, default=YellowBlockDetector.DEFAULT_MAX_AREA)
    parser.add_argument("--target-select", default="largest",
                        choices=["largest", "center"])
    args = parser.parse_args()

    # Apply HSV defaults from CLI
    detector_config['h_min'] = args.h_min
    detector_config['h_max'] = args.h_max
    detector_config['s_min'] = args.s_min
    detector_config['v_min'] = args.v_min
    detector_config['min_area'] = args.min_area
    detector_config['max_area'] = args.max_area
    detector_config['target_select'] = args.target_select

    preview_cfg['width'] = args.preview_width
    preview_cfg['height'] = args.preview_height
    preview_cfg['fps'] = args.preview_fps
    preview_cfg['jpeg_quality'] = args.jpeg_quality

    log_msg("[START] Q6A Yellow Block Detector")
    log_msg(f"[START] http://{args.host}:{args.port}/")
    log_msg(f"[START] preview={args.preview_width}x{args.preview_height}@{args.preview_fps} "
            f"jpeg_q={args.jpeg_quality} detect_fps={args.detect_fps}")

    # Start threads
    threading.Thread(target=capture_thread_fn, args=(args,), daemon=True,
                     name="capture").start()
    threading.Thread(target=detect_thread_fn, args=(args,), daemon=True,
                     name="detect").start()

    time.sleep(2)
    if camera_state['error']:
        log_msg(f"[WARNING] Camera error: {camera_state['error']}")

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
