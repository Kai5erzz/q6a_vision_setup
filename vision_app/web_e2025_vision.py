#!/usr/bin/env python3
"""
E2025 Vision WebView - 2025 电赛 E 题视觉 Web 面板 (v3).

High-speed camera capture + E2025Detector + low-fps WebView.

Modes:
  - target_only (default): Only detect border, rings, center
  - full_e2025: Full E-problem mode with laser detection

Usage:
    source ~/q6a_vision_setup/scripts/activate_env.sh
    # Target-only mode (default)
    python3 web_e2025_vision.py --device /dev/video2 --width 640 --height 480 --fps 200 --port 8092
    # Full E2025 mode
    python3 web_e2025_vision.py --full-e2025 --port 8092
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
from e2025_detector import E2025Detector

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
_latest_raw = {'frame': None, 'seq': 0, 'ts': 0.0}
_raw_lock = threading.Lock()

_latest_overlay = {'frame': None, 'seq': 0}
_overlay_lock = threading.Lock()

_latest_jpeg = {'bytes': None, 'seq': 0}
_jpeg_lock = threading.Lock()

_latest_result = {}
_result_lock = threading.Lock()

camera_state = {
    'device': '', 'resolution': '', 'fourcc': '',
    'requested_fps': 0, 'actual_fps': 0, 'error': None,
}

perf_state = {
    'capture_fps': 0.0,
    'detect_fps': 0.0,
    'detect_ms': 0.0,
    'detect_ms_avg': 0.0,
    'stream_fps': 0.0,
    'jpeg_ms': 0.0,
    'frame_age_ms': 0.0,
    'total_frames': 0,
}

# Stability metrics (rolling window)
_stability = {
    'frame_ok_count': 0,
    'rings_ok_count': 0,
    'total_detects': 0,
    'detect_ms_list': [],
    'window_size': 100,
}

profile_state = {
    'name': '', 'use_case': '', 'expected_fps': 0,
}

preview_cfg = {'width': 640, 'height': 360, 'fps': 15, 'jpeg_quality': 65}
mask_show = 'none'  # 'none', 'red', 'white', 'black'
_freeze_target = False
_frozen_target_center = None

_client_count = 0
_client_lock = threading.Lock()

log_buffer = []
LOG_MAX = 200

_detector = None
_detector_lock = threading.Lock()

_mode_target_only = True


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
    log_msg(f"[CAPTURE] Opening {args.device}...")
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        camera_state['error'] = f"Cannot open {args.device}"
        log_msg(f"[ERROR] {camera_state['error']}")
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

    camera_state['device'] = args.device
    camera_state['resolution'] = f"{actual_w}x{actual_h}"
    camera_state['fourcc'] = actual_fourcc
    camera_state['requested_fps'] = args.fps
    camera_state['actual_fps'] = actual_fps
    camera_state['error'] = None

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
        with _raw_lock:
            _latest_raw['frame'] = frame
            _latest_raw['seq'] = seq
            _latest_raw['ts'] = now
        perf_state['total_frames'] = seq
        if now - win_start >= 1.0:
            perf_state['capture_fps'] = round(win_count / (now - win_start), 1)
            win_start = now
            win_count = 0


# ---------------------------------------------------------------------------
# Thread 2: Detect
# ---------------------------------------------------------------------------

def detect_thread_fn(args):
    global _detector

    _detector = E2025Detector(
        target_only=_mode_target_only,
        black_threshold=args.black_threshold,
        white_v_min=args.white_v_min,
        white_s_max=args.white_s_max,
        roi_shrink=args.roi_shrink,
        roi_shrink_inner=getattr(args, 'roi_shrink_inner', 0.10),
        line_bg_kernel=getattr(args, 'line_bg_kernel', 31),
        hough_dp=getattr(args, 'hough_dp', 1.15),
        hough_param2=getattr(args, 'hough_param2', 10),
        min_ring_radius_ratio=getattr(args, 'min_ring_radius_ratio', 0.08),
        max_ring_radius_ratio=getattr(args, 'max_ring_radius_ratio', 0.45),
        center_search_radius=getattr(args, 'center_search_radius', 30),
        fast_mode=args.fast_mode,
    )
    mode_str = "target_only" if _mode_target_only else "full_e2025"
    log_msg(f"[DETECT] E2025Detector v4 ready (mode={mode_str}, fast_mode={args.fast_mode})")

    win_start = time.monotonic()
    win_count = 0
    last_seq_seen = 0

    while True:
        with _raw_lock:
            raw = _latest_raw['frame']
            raw_seq = _latest_raw['seq']
            raw_ts = _latest_raw['ts']

        if raw is None:
            time.sleep(0.01)
            continue
        if raw_seq == last_seq_seen:
            time.sleep(0.002)
            continue
        last_seq_seen = raw_seq

        if raw_ts > 0:
            perf_state['frame_age_ms'] = round((time.monotonic() - raw_ts) * 1000, 1)

        with _detector_lock:
            det = _detector

        result = det.detect(raw)

        # Freeze target center - only lock once, don't update during freeze
        global _freeze_target, _frozen_target_center
        if _freeze_target and _frozen_target_center is None and result.get('target_center'):
            # First freeze: lock current target center
            _frozen_target_center = list(result['target_center'])
            log_msg(f"[FREEZE] Target center locked at ({_frozen_target_center[0]:.1f}, {_frozen_target_center[1]:.1f})")
        if _freeze_target and _frozen_target_center is not None:
            result['target_center'] = list(_frozen_target_center)
            if not _mode_target_only and result.get('laser_center'):
                result['err_x'] = round(result['laser_center'][0] - _frozen_target_center[0], 1)
                result['err_y'] = round(result['laser_center'][1] - _frozen_target_center[1], 1)
                result['status'] = 'OK'
            elif not _mode_target_only:
                result['err_x'] = 0.0
                result['err_y'] = 0.0
                result['status'] = 'NO_LASER'
            result['target_frozen'] = True
        else:
            result['target_frozen'] = False

        with _result_lock:
            _latest_result.clear()
            _latest_result.update(result)

        perf_state['detect_ms'] = result.get('detect_ms', 0)

        # Update stability metrics
        _stability['total_detects'] += 1
        _stability['detect_ms_list'].append(result.get('detect_ms', 0))
        if result.get('red_rings', {}).get('found'):
            _stability['rings_ok_count'] += 1
        if result.get('status') == 'OK':
            _stability['frame_ok_count'] += 1
        # Trim rolling window
        ws = _stability['window_size']
        if len(_stability['detect_ms_list']) > ws:
            _stability['detect_ms_list'] = _stability['detect_ms_list'][-ws:]
        # Update perf_state
        n = max(1, _stability['total_detects'])
        perf_state['frame_ok_rate'] = round(_stability['frame_ok_count'] / n, 3)
        perf_state['rings_ok_rate'] = round(_stability['rings_ok_count'] / n, 3)
        dms = _stability['detect_ms_list']
        if dms:
            perf_state['detect_ms_avg'] = round(float(np.mean(dms)), 1)

        # Draw overlay
        vis = det.draw_overlay(raw, result)

        # Show mask if requested
        global mask_show
        if mask_show != 'none':
            mask_key = f'{mask_show}_mask'
            mask = result.get(mask_key)
            if mask is None:
                mask = det.get_mask(raw, mask_show)
            mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mh, mw = mask_color.shape[:2]
            sh = vis.shape[0] // 3
            sw = int(mw * sh / mh)
            small_mask = cv2.resize(mask_color, (sw, sh))
            vis[0:sh, vis.shape[1] - sw:vis.shape[1]] = small_mask
            cv2.putText(vis, f"{mask_show} mask", (vis.shape[1] - sw, sh + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        with _overlay_lock:
            _latest_overlay['frame'] = vis
            _latest_overlay['seq'] = raw_seq

        win_count += 1
        now = time.monotonic()
        if now - win_start >= 1.0:
            perf_state['detect_fps'] = round(win_count / (now - win_start), 1)
            win_start = now
            win_count = 0


# ---------------------------------------------------------------------------
# MJPEG stream
# ---------------------------------------------------------------------------

def _encode_preview(frame, quality, pw, ph):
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
    target_interval = 1.0 / preview_cfg['fps'] if preview_cfg['fps'] > 0 else 0.067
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
                jpeg_bytes = _encode_preview(overlay, quality, pw, ph)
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
# HTML template (target-only mode - simplified)
# ---------------------------------------------------------------------------

HTML_TEMPLATE_TARGET_ONLY = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E2025 Target Detection</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0a0a12;color:#eee;font-family:'Segoe UI',Arial,sans-serif}
.header{background:#0d1b2a;padding:12px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px #1b2838}
.header h1{color:#00ff88;font-size:20px}
.header .badge{background:#00ff88;color:#111;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:700}
.header .status{font-size:13px;color:#888}
.main{display:grid;grid-template-columns:1fr 320px;gap:0;min-height:calc(100vh - 52px)}
.video-area{position:relative;background:#000;display:flex;align-items:center;justify-content:center}
.video-area img{max-width:100%;max-height:calc(100vh - 52px)}
.sidebar{background:#0d1b2a;padding:15px;overflow-y:auto;max-height:calc(100vh - 52px)}
.section{margin-bottom:10px;background:#1b2838;border-radius:8px;padding:10px}
.section h3{color:#00ff88;font-size:11px;margin-bottom:5px;text-transform:uppercase;letter-spacing:1px}
.row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:2px}
.row .label{color:#888}
.row .value{color:#fff;font-weight:600}
.row .value.ok{color:#00ff88}
.row .value.lost{color:#ff4444}
.row .value.warn{color:#ff6600}
.btn{display:inline-block;padding:4px 10px;border:none;border-radius:4px;cursor:pointer;font-size:11px;font-weight:600;margin:2px}
.btn-green{background:#00ff88;color:#111}
.btn-gray{background:#444;color:#eee}
.btn:hover{opacity:.85}
select{background:#1b2838;color:#eee;border:1px:#444;border-radius:4px;padding:3px 6px;font-size:11px}
</style>
</head>
<body>
<div class="header">
  <h1>E2025 Target Detection</h1>
  <span class="badge">TARGET ONLY</span>
  <div class="status" id="headerStatus">Connecting...</div>
</div>
<div class="main">
  <div class="video-area"><img id="stream" src="/stream"></div>
  <div class="sidebar">
    <div class="section">
      <h3>Camera</h3>
      <div class="row"><span class="label">Device</span><span class="value" id="camDev">-</span></div>
      <div class="row"><span class="label">Resolution</span><span class="value" id="camRes">-</span></div>
      <div class="row"><span class="label">capture_fps</span><span class="value" id="camFps">-</span></div>
    </div>
    <div class="section">
      <h3>Detection</h3>
      <div class="row"><span class="label">Status</span><span class="value" id="dStatus">-</span></div>
      <div class="row"><span class="label">detect_fps</span><span class="value" id="dFps">-</span></div>
      <div class="row"><span class="label">detect_ms</span><span class="value" id="dMs">-</span></div>
      <div class="row"><span class="label">frame_age_ms</span><span class="value" id="dAge">-</span></div>
    </div>
    <div class="section">
      <h3>Frame (Border)</h3>
      <div class="row"><span class="label">found</span><span class="value" id="bfFound">-</span></div>
      <div class="row"><span class="label">method</span><span class="value" id="bfMethod">-</span></div>
      <div class="row"><span class="label">center</span><span class="value" id="bfCenter">-</span></div>
    </div>
    <div class="section">
      <h3>Concentric Rings</h3>
      <div class="row"><span class="label">found</span><span class="value" id="rrFound">-</span></div>
      <div class="row"><span class="label">method</span><span class="value" id="rrMethod">-</span></div>
      <div class="row"><span class="label">rings</span><span class="value" id="rrCount">-</span></div>
      <div class="row"><span class="label">center</span><span class="value" id="rrCenter">-</span></div>
    </div>
    <div class="section">
      <h3>Center Dot</h3>
      <div class="row"><span class="label">found</span><span class="value" id="cdFound">-</span></div>
      <div class="row"><span class="label">center</span><span class="value" id="cdCenter">-</span></div>
    </div>
    <div class="section">
      <h3>Target Center</h3>
      <div class="row"><span class="label">center</span><span class="value" id="tcCenter">-</span></div>
      <div class="row"><span class="label">frozen</span><span class="value" id="tcFrozen">-</span></div>
    </div>
    <div class="section">
      <h3>Stability</h3>
      <div class="row"><span class="label">frame_ok_rate</span><span class="value" id="sFrameOk">-</span></div>
      <div class="row"><span class="label">rings_ok_rate</span><span class="value" id="sRingsOk">-</span></div>
      <div class="row"><span class="label">detect_ms_avg</span><span class="value" id="sDetMsAvg">-</span></div>
    </div>
    <div class="section">
      <h3>Preview</h3>
      <div class="row"><span class="label">stream_fps</span><span class="value" id="pFps">-</span></div>
      <div class="row"><span class="label">clients</span><span class="value" id="pClients">-</span></div>
    </div>
    <div class="section">
      <h3>Mask Display</h3>
      <select id="maskSelect" onchange="setMask(this.value)">
        <option value="none">None</option>
        <option value="gray">Gray Line Mask</option>
        <option value="white">White Mask</option>
        <option value="black">Black Mask</option>
      </select>
    </div>
    <div class="section">
      <h3>Actions</h3>
      <button class="btn btn-green" onclick="doSnapshot()">Snapshot</button>
      <button class="btn btn-green" onclick="doSaveRaw()">Save Raw</button>
      <button class="btn btn-green" onclick="doFreeze()">Freeze</button>
      <button class="btn btn-gray" onclick="doUnfreeze()">Unfreeze</button>
      <span id="actionResult" style="font-size:10px;color:#aaa;margin-left:4px;"></span>
    </div>
    <div class="section">
      <h3>Logs <button class="btn btn-gray" onclick="refreshLogs()">Refresh</button></h3>
      <div id="logBox" style="background:#050510;color:#0f0;font-family:monospace;font-size:10px;padding:5px;border-radius:4px;max-height:120px;overflow-y:auto;white-space:pre-wrap;"></div>
    </div>
  </div>
</div>
<script>
function poll(){
  fetch('/api/status').then(r=>r.json()).then(d=>{
    document.getElementById('headerStatus').textContent=
      `${d.camera.device} | ${d.camera.resolution} | cap=${d.perf.capture_fps} det=${d.perf.detect_fps}`;
    document.getElementById('camDev').textContent=d.camera.device;
    document.getElementById('camRes').textContent=d.camera.resolution;
    document.getElementById('camFps').textContent=d.perf.capture_fps;
    document.getElementById('dFps').textContent=d.perf.detect_fps;
    document.getElementById('dMs').textContent=d.perf.detect_ms;
    document.getElementById('dAge').textContent=d.perf.frame_age_ms;
    let st=document.getElementById('dStatus');
    st.textContent=d.result.status||'-';
    st.className='value '+(d.result.status==='OK'?'ok':d.result.status==='LOST'?'lost':'warn');
    // Frame
    let bf=d.result.black_frame||{};
    document.getElementById('bfFound').textContent=bf.found?'YES':'no';
    document.getElementById('bfMethod').textContent=bf.method||'-';
    document.getElementById('bfCenter').textContent=bf.center?bf.center.map(v=>Math.round(v)).join(','):'-';
    // Rings
    let rr=d.result.red_rings||{};
    document.getElementById('rrFound').textContent=rr.found?'YES':'no';
    document.getElementById('rrMethod').textContent=rr.method||'-';
    document.getElementById('rrCount').textContent=rr.rings?rr.rings.length:0;
    document.getElementById('rrCenter').textContent=rr.center?rr.center.map(v=>Math.round(v)).join(','):'-';
    // Center dot
    let cd=d.result.center_dot||{};
    document.getElementById('cdFound').textContent=cd.found?'YES':'no';
    document.getElementById('cdCenter').textContent=cd.center?cd.center.map(v=>Math.round(v)).join(','):'-';
    // Target center
    let tc=d.result.target_center;
    document.getElementById('tcCenter').textContent=tc?tc.map(v=>Math.round(v)).join(','):'-';
    document.getElementById('tcFrozen').textContent=d.result.target_frozen?'FROZEN':'-';
    // Stability
    document.getElementById('sFrameOk').textContent=(d.perf.frame_ok_rate*100).toFixed(1)+'%';
    document.getElementById('sRingsOk').textContent=(d.perf.rings_ok_rate*100).toFixed(1)+'%';
    document.getElementById('sDetMsAvg').textContent=d.perf.detect_ms_avg||'-';
    // Preview
    document.getElementById('pFps').textContent=d.perf.stream_fps;
    document.getElementById('pClients').textContent=d.preview.client_count;
  }).catch(()=>{});
}
function doSnapshot(){fetch('/api/snapshot',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.message;});}
function doSaveRaw(){fetch('/api/save_raw',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.ok?'Saved':'Failed';});}
function doFreeze(){fetch('/api/freeze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({freeze:true})}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent='Frozen';});}
function doUnfreeze(){fetch('/api/freeze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({freeze:false})}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent='Unfrozen';});}
function refreshLogs(){fetch('/api/logs').then(r=>r.json()).then(d=>{document.getElementById('logBox').textContent=d.logs.join('\n');document.getElementById('logBox').scrollTop=99999;});}
function setMask(v){fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mask:v})});}
setInterval(poll,500);setInterval(refreshLogs,3000);poll();refreshLogs();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# HTML template (full E2025 mode - original)
# ---------------------------------------------------------------------------

HTML_TEMPLATE_FULL = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E2025 Vision (Full Mode)</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0a0a12;color:#eee;font-family:'Segoe UI',Arial,sans-serif}
.header{background:#0d1b2a;padding:12px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px #1b2838}
.header h1{color:#ff00ff;font-size:20px}
.header .badge{background:#ff00ff;color:#fff;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:700}
.header .status{font-size:13px;color:#888}
.main{display:grid;grid-template-columns:1fr 380px;gap:0;min-height:calc(100vh - 52px)}
.video-area{position:relative;background:#000;display:flex;align-items:center;justify-content:center}
.video-area img{max-width:100%;max-height:calc(100vh - 52px)}
.sidebar{background:#0d1b2a;padding:15px;overflow-y:auto;max-height:calc(100vh - 52px)}
.section{margin-bottom:12px;background:#1b2838;border-radius:8px;padding:12px}
.section h3{color:#ff00ff;font-size:12px;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px}
.row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.row .label{color:#888}
.row .value{color:#fff;font-weight:600}
.row .value.ok{color:#00ff88}
.row .value.lost{color:#ff4444}
.row .value.warn{color:#ff6600}
.btn{display:inline-block;padding:5px 12px;border:none;border-radius:4px;cursor:pointer;font-size:11px;font-weight:600;margin:2px}
.btn-green{background:#00ff88;color:#111}
.btn-gray{background:#444;color:#eee}
.btn-blue{background:#00bfff;color:#111}
.btn:hover{opacity:.85}
select{background:#1b2838;color:#eee;border:1px:#444;border-radius:4px;padding:3px 6px;font-size:11px}
</style>
</head>
<body>
<div class="header">
  <h1>E2025 Vision</h1>
  <span class="badge">FULL MODE</span>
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
      <div class="row"><span class="label">capture_fps</span><span class="value" id="camFps">-</span></div>
    </div>
    <div class="section">
      <h3>Detection</h3>
      <div class="row"><span class="label">detect_fps</span><span class="value" id="dFps">-</span></div>
      <div class="row"><span class="label">detect_ms</span><span class="value" id="dMs">-</span></div>
      <div class="row"><span class="label">frame_age_ms</span><span class="value" id="dAge">-</span></div>
      <div class="row"><span class="label">status</span><span class="value" id="dStatus">-</span></div>
      <div class="row"><span class="label">target_frozen</span><span class="value" id="dFrozen">-</span></div>
    </div>
    <div class="section">
      <h3>Timing (ms)</h3>
      <div class="row"><span class="label">preprocess</span><span class="value" id="tPre">-</span></div>
      <div class="row"><span class="label">border</span><span class="value" id="tBorder">-</span></div>
      <div class="row"><span class="label">red_rings</span><span class="value" id="tRings">-</span></div>
      <div class="row"><span class="label">center_dot</span><span class="value" id="tDot">-</span></div>
      <div class="row"><span class="label">laser_dot</span><span class="value" id="tLaser">-</span></div>
      <div class="row"><span class="label">total</span><span class="value" id="tTotal">-</span></div>
    </div>
    <div class="section">
      <h3>Frame (Border)</h3>
      <div class="row"><span class="label">found</span><span class="value" id="bfFound">-</span></div>
      <div class="row"><span class="label">method</span><span class="value" id="bfMethod">-</span></div>
      <div class="row"><span class="label">area</span><span class="value" id="bfArea">-</span></div>
      <div class="row"><span class="label">center</span><span class="value" id="bfCenter">-</span></div>
    </div>
    <div class="section">
      <h3>Red Rings</h3>
      <div class="row"><span class="label">found</span><span class="value" id="rrFound">-</span></div>
      <div class="row"><span class="label">center</span><span class="value" id="rrCenter">-</span></div>
      <div class="row"><span class="label">method</span><span class="value" id="rrMethod">-</span></div>
      <div class="row"><span class="label">rings</span><span class="value" id="rrCount">-</span></div>
    </div>
    <div class="section">
      <h3>Center Dot</h3>
      <div class="row"><span class="label">found</span><span class="value" id="cdFound">-</span></div>
      <div class="row"><span class="label">center</span><span class="value" id="cdCenter">-</span></div>
      <div class="row"><span class="label">area</span><span class="value" id="cdArea">-</span></div>
    </div>
    <div class="section">
      <h3>Laser Dot</h3>
      <div class="row"><span class="label">found</span><span class="value" id="ldFound">-</span></div>
      <div class="row"><span class="label">center</span><span class="value" id="ldCenter">-</span></div>
      <div class="row"><span class="label">area</span><span class="value" id="ldArea">-</span></div>
    </div>
    <div class="section">
      <h3>Error</h3>
      <div class="row"><span class="label">err_x</span><span class="value" id="eX">-</span></div>
      <div class="row"><span class="label">err_y</span><span class="value" id="eY">-</span></div>
    </div>
    <div class="section">
      <h3>Preview</h3>
      <div class="row"><span class="label">stream_fps</span><span class="value" id="pFps">-</span></div>
      <div class="row"><span class="label">clients</span><span class="value" id="pClients">-</span></div>
    </div>
    <div class="section">
      <h3>Mask Display</h3>
      <select id="maskSelect" onchange="setMask(this.value)">
        <option value="none">None</option>
        <option value="gray">Gray Line Mask</option>
        <option value="black">Black Mask</option>
        <option value="red">Red Mask</option>
        <option value="laser">Laser Mask</option>
      </select>
    </div>
    <div class="section">
      <h3>Actions</h3>
      <button class="btn btn-green" onclick="doSnapshot()">Snapshot</button>
      <button class="btn btn-blue" onclick="doSaveRaw()">Save Raw</button>
      <button class="btn btn-blue" onclick="doSaveMasks()">Save Masks</button>
      <span id="actionResult" style="font-size:11px;color:#aaa;margin-left:8px;"></span>
    </div>
    <div class="section">
      <h3>Target Center</h3>
      <button class="btn btn-green" id="freezeBtn" onclick="doFreeze()">Freeze Target</button>
      <button class="btn btn-gray" id="unfreezeBtn" onclick="doUnfreeze()">Unfreeze</button>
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
    document.getElementById('headerStatus').textContent=
      `${d.camera.device} | ${d.camera.resolution} | cap=${d.perf.capture_fps} det=${d.perf.detect_fps}`;
    document.getElementById('camDev').textContent=d.camera.device;
    document.getElementById('camRes').textContent=d.camera.resolution;
    document.getElementById('camFourcc').textContent=d.camera.fourcc;
    document.getElementById('camFps').textContent=d.perf.capture_fps;
    document.getElementById('dFps').textContent=d.perf.detect_fps;
    document.getElementById('dMs').textContent=d.perf.detect_ms;
    document.getElementById('dAge').textContent=d.perf.frame_age_ms;
    let st=document.getElementById('dStatus');
    st.textContent=d.result.status||'-';
    st.className='value '+(d.result.status==='OK'?'ok':d.result.status==='LOST'?'lost':'warn');
    let bf=d.result.black_frame||{};
    document.getElementById('bfFound').textContent=bf.found?'YES':'no';
    document.getElementById('bfMethod').textContent=bf.method||'-';
    document.getElementById('bfArea').textContent=bf.area?Math.round(bf.area):'-';
    document.getElementById('bfCenter').textContent=bf.center?bf.center.map(v=>Math.round(v)).join(','):'-';
    let rr=d.result.red_rings||{};
    document.getElementById('rrFound').textContent=rr.found?'YES':'no';
    document.getElementById('rrCenter').textContent=rr.center?rr.center.map(v=>Math.round(v)).join(','):'-';
    document.getElementById('rrMethod').textContent=rr.method||'-';
    document.getElementById('rrCount').textContent=rr.rings?rr.rings.length:0;
    let cd=d.result.center_dot||{};
    document.getElementById('cdFound').textContent=cd.found?'YES':'no';
    document.getElementById('cdCenter').textContent=cd.center?cd.center.map(v=>Math.round(v)).join(','):'-';
    document.getElementById('cdArea').textContent=cd.area?Math.round(cd.area):'-';
    let ld=d.result.laser_dot||{};
    document.getElementById('ldFound').textContent=ld.found?'YES':'no';
    document.getElementById('ldCenter').textContent=ld.center?ld.center.map(v=>Math.round(v)).join(','):'-';
    document.getElementById('ldArea').textContent=ld.area?Math.round(ld.area):'-';
    document.getElementById('eX').textContent=d.result.err_x||'-';
    document.getElementById('eY').textContent=d.result.err_y||'-';
    let t=d.result.timing||{};
    document.getElementById('tPre').textContent=t.preprocess_ms||'-';
    document.getElementById('tBorder').textContent=t.border_ms||'-';
    document.getElementById('tRings').textContent=t.red_rings_ms||'-';
    document.getElementById('tDot').textContent=t.center_dot_ms||'-';
    document.getElementById('tLaser').textContent=t.laser_dot_ms||'-';
    document.getElementById('tTotal').textContent=t.total_ms||'-';
    let fr=document.getElementById('dFrozen');
    fr.textContent=d.result.target_frozen?'FROZEN':'-';
    fr.className='value '+(d.result.target_frozen?'warn':'');
    document.getElementById('pFps').textContent=d.perf.stream_fps;
    document.getElementById('pClients').textContent=d.preview.client_count;
  }).catch(()=>{});
}
function doSnapshot(){fetch('/api/snapshot',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.message;});}
function doSaveRaw(){fetch('/api/save_raw',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.ok?'Saved':'Failed';});}
function doSaveMasks(){fetch('/api/save_masks',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.ok?'Saved':'Failed';});}
function doFreeze(){fetch('/api/freeze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({freeze:true})}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent='Target frozen';});}
function doUnfreeze(){fetch('/api/freeze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({freeze:false})}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent='Target unfrozen';});}
function refreshLogs(){fetch('/api/logs').then(r=>r.json()).then(d=>{document.getElementById('logBox').textContent=d.logs.join('\n');document.getElementById('logBox').scrollTop=99999;});}
function setMask(v){fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mask:v})});}
setInterval(poll,500);setInterval(refreshLogs,3000);poll();refreshLogs();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    if _mode_target_only:
        return render_template_string(HTML_TEMPLATE_TARGET_ONLY)
    else:
        return render_template_string(HTML_TEMPLATE_FULL)


@app.route('/stream')
def stream():
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={'Cache-Control': 'no-cache,no-store,must-revalidate',
                             'Pragma': 'no-cache', 'Expires': '0',
                             'X-Accel-Buffering': 'no'})


def _convert_numpy(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_numpy(v) for v in obj]
    return obj


@app.route('/api/status')
def api_status():
    with _client_lock:
        cc = _client_count
    with _result_lock:
        res = _convert_numpy(dict(_latest_result))
    return jsonify({
        'camera': dict(camera_state),
        'perf': dict(perf_state),
        'result': res,
        'preview': {**preview_cfg, 'client_count': cc},
        'profile': dict(profile_state),
        'mode': 'target_only' if _mode_target_only else 'full_e2025',
    })


@app.route('/api/result')
def api_result():
    with _result_lock:
        return jsonify(_convert_numpy(dict(_latest_result)))


@app.route('/api/snapshot', methods=['POST'])
def api_snapshot():
    snap_dir = os.path.expanduser("~/q6a_vision_setup/logs/web_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with _overlay_lock:
        overlay = _latest_overlay['frame']
    if overlay is None:
        return jsonify({'ok': False, 'message': 'No frame'})
    filename = f"e2025_{ts}.jpg"
    filepath = os.path.join(snap_dir, filename)
    cv2.imwrite(filepath, overlay)
    log_msg(f"[SNAPSHOT] {filepath}")
    return jsonify({'ok': True, 'message': f'Saved: {filename}', 'path': filepath})


@app.route('/api/config', methods=['POST'])
def api_config():
    global mask_show
    data = request.get_json(force=True)
    if 'mask' in data:
        mask_show = data['mask']
    with _detector_lock:
        if _detector:
            for key in ['black_threshold', 'white_v_min', 'white_s_max', 'roi_shrink',
                        'roi_shrink_inner', 'line_bg_kernel', 'hough_dp', 'hough_param2',
                        'min_ring_radius_ratio', 'max_ring_radius_ratio',
                        'center_search_radius']:
                if key in data:
                    setattr(_detector, key, float(data[key]))
    return jsonify({'ok': True, 'mask': mask_show})


@app.route('/api/logs')
def api_logs():
    return jsonify({'logs': list(log_buffer)})


@app.route('/api/freeze', methods=['POST'])
def api_freeze():
    global _freeze_target, _frozen_target_center
    data = request.get_json(force=True)
    if data.get('freeze'):
        _freeze_target = True
        log_msg("[FREEZE] Target center frozen")
        return jsonify({'ok': True, 'frozen': True})
    else:
        _freeze_target = False
        _frozen_target_center = None
        log_msg("[FREEZE] Target center unfrozen")
        return jsonify({'ok': True, 'frozen': False})


@app.route('/api/save_raw', methods=['POST'])
def api_save_raw():
    snap_dir = os.path.expanduser("~/q6a_vision_setup/logs/web_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with _raw_lock:
        frame = _latest_raw['frame']
    if frame is None:
        return jsonify({'ok': False, 'message': 'No frame'})
    filepath = os.path.join(snap_dir, f"e2025_raw_{ts}.jpg")
    cv2.imwrite(filepath, frame)
    log_msg(f"[SAVE RAW] {filepath}")
    return jsonify({'ok': True, 'path': filepath})


@app.route('/api/save_masks', methods=['POST'])
def api_save_masks():
    snap_dir = os.path.expanduser("~/q6a_vision_setup/logs/web_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with _result_lock:
        res = dict(_latest_result)
    saved = []
    for key in ('gray_mask', 'black_mask', 'white_mask'):
        mask = res.get(key)
        if mask is not None:
            filepath = os.path.join(snap_dir, f"e2025_{key}_{ts}.jpg")
            cv2.imwrite(filepath, mask)
            saved.append(filepath)
    log_msg(f"[SAVE MASKS] {saved}")
    return jsonify({'ok': True, 'paths': saved})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global _mode_target_only

    parser = argparse.ArgumentParser(description="E2025 Vision WebView")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--fps", type=int, default=200)
    parser.add_argument("--preview-width", type=int, default=640)
    parser.add_argument("--preview-height", type=int, default=360)
    parser.add_argument("--preview-fps", type=int, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=65)
    parser.add_argument("--target-only", action="store_true", default=True,
                        help="Target-only mode: detect border/rings/center only (default)")
    parser.add_argument("--full-e2025", action="store_true", default=False,
                        help="Full E2025 mode: include laser detection")
    parser.add_argument("--black-threshold", type=int, default=80)
    parser.add_argument("--white-v-min", type=int, default=120,
                        help="White paper V minimum (HSV)")
    parser.add_argument("--white-s-max", type=int, default=80,
                        help="White paper S maximum (HSV)")
    parser.add_argument("--roi-shrink", type=float, default=0.03)
    parser.add_argument("--roi-shrink-inner", type=float, default=0.10,
                        help="Inner ROI shrink to exclude border edges")
    parser.add_argument("--line-bg-kernel", type=int, default=31,
                        help="Background subtraction kernel for line detection")
    parser.add_argument("--hough-dp", type=float, default=1.15)
    parser.add_argument("--hough-param2", type=int, default=10,
                        help="HoughCircles param2 (lower = more circles)")
    parser.add_argument("--min-ring-radius-ratio", type=float, default=0.08)
    parser.add_argument("--max-ring-radius-ratio", type=float, default=0.45)
    parser.add_argument("--center-search-radius", type=int, default=30,
                        help="Radius to search for center dot (px)")
    parser.add_argument("--fast-mode", action="store_true", default=False,
                        help="Reduce border/rings detection frequency for speed")
    parser.add_argument("--profile-name", default="", help="Camera profile name for display")
    parser.add_argument("--profile-use-case", default="", help="Profile use case description")
    parser.add_argument("--profile-expected-fps", type=int, default=0, help="Expected capture FPS")
    args = parser.parse_args()

    # Determine mode
    if args.full_e2025:
        _mode_target_only = False
    else:
        _mode_target_only = True

    preview_cfg['width'] = args.preview_width
    preview_cfg['height'] = args.preview_height
    preview_cfg['fps'] = args.preview_fps
    preview_cfg['jpeg_quality'] = args.jpeg_quality

    mode_str = "TARGET ONLY" if _mode_target_only else "FULL E2025"
    log_msg(f"[START] E2025 Vision WebView ({mode_str})")
    log_msg(f"[START] http://{args.host}:{args.port}/")
    log_msg(f"[START] Capture: {args.device} {args.width}x{args.height} {args.fourcc} {args.fps}fps")

    profile_state['name'] = args.profile_name
    profile_state['use_case'] = args.profile_use_case
    profile_state['expected_fps'] = args.profile_expected_fps
    if args.profile_name:
        log_msg(f"[PROFILE] {args.profile_name} ({args.profile_use_case})")

    threading.Thread(target=capture_thread_fn, args=(args,), daemon=True, name="capture").start()
    threading.Thread(target=detect_thread_fn, args=(args,), daemon=True, name="detect").start()

    time.sleep(2)
    if camera_state['error']:
        log_msg(f"[WARNING] {camera_state['error']}")

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
