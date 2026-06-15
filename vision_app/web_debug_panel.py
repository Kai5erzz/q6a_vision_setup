#!/usr/bin/env python3
"""
Q6A Web Debug Panel - Vision Debugging Dashboard (Optimized)

Multi-threaded architecture for low-latency web preview:
  - capture_thread: reads raw frames from camera at full FPS
  - detect_thread: runs detection, draws overlays, updates target
  - serial_thread: sends serial output independently
  - MJPEG generator: reads latest overlay, encodes at preview resolution/FPS

Web clients cannot block capture, detection, or serial output.

Usage:
    python3 web_debug_panel.py --host 0.0.0.0 --port 8080 --detector color --low-latency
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
from camera_utils import auto_detect_camera, fourcc_str, open_camera
from detectors import (PlaceholderDetector, ColorBlobDetector,
                        ArucoDetector, AprilTagDetector,
                        YoloDetector, YoloPersonDetector, HogPersonDetector,
                        create_detector)

# Optional serial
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
# Shared state — protected by lightweight locks
# ---------------------------------------------------------------------------

# Latest raw frame from camera (full resolution BGR)
_latest_raw = {'frame': None, 'seq': 0}
_raw_lock = threading.Lock()

# Latest overlay frame (full resolution BGR, with drawings)
_latest_overlay = {'frame': None, 'mask': None, 'seq': 0}
_overlay_lock = threading.Lock()

# Latest JPEG bytes for streaming (preview resolution, encoded)
_latest_jpeg = {'bytes': None, 'seq': 0}
_jpeg_lock = threading.Lock()

# Vision target (updated by detect_thread)
target_state = {
    'cx': 0.0, 'cy': 0.0,
    'err_x': 0.0, 'err_y': 0.0,
    'confidence': 0.0, 'status': 'LOST',
    'bbox': [0, 0, 0, 0],
    'class_name': '',
    'class_id': -1,
}
_target_lock = threading.Lock()

# Camera info
camera_state = {
    'device': 'Unknown', 'device_name': '',
    'resolution': '0x0', 'fourcc': 'MJPG',
    'actual_fps': 0, 'error': None,
}

# Performance counters (updated by each thread)
perf_state = {
    'capture_fps': 0.0,
    'detect_fps': 0.0,
    'detect_ms': 0.0,
    'stream_fps': 0.0,
    'jpeg_ms': 0.0,
    'loop_ms': 0.0,
}

# Serial state
serial_state = {
    'serial_ok': False, 'serial_port': '', 'send_rate': 0,
}

# Detector config (mutable via API)
detector_config = {
    'type': 'color',
    'h_min': 0, 'h_max': 10,
    's_min': 120, 's_max': 255,
    'v_min': 100, 'v_max': 255,
    'min_area': 200,
}

# Detector instance
_detector = None
_detector_lock = threading.Lock()

# YOLO-specific state
yolo_state = {
    'enabled': False,
    'model_path': '',
    'imgsz': 320,
    'conf': 0.35,
    'iou': 0.45,
    'max_det': 10,
    'target_select': 'largest',
    'infer_ms': 0.0,
    'yolo_fps': 0.0,
    'detection_count': 0,
    'selected_class': '',
    'error': None,
}

# Record state
record_state = {
    'recording': False, 'record_dir': '',
    'record_count': 0, 'last_snapshot': '',
}

# Client counter for stream
_client_count = 0
_client_lock = threading.Lock()

# Log buffer
log_buffer = []
LOG_MAX = 200

# Preview config (set from args)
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

    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc,
        width=args.width, height=args.height, fps=args.fps)

    if cap is None:
        camera_state['error'] = 'Failed to open camera'
        log_msg("[ERROR] Failed to open camera")
        return

    # Minimise camera buffer to reduce latency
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

    # Create initial detector
    with _detector_lock:
        det_type = detector_config['type']
        if det_type in ('yolo', 'yolo_person'):
            det_kwargs = {
                'model_path': args.yolo_model,
                'imgsz': args.yolo_imgsz,
                'conf': args.yolo_conf,
                'iou': args.yolo_iou,
                'max_det': args.yolo_max_det,
                'target_select': args.target_select,
                'download_model': args.download_model,
            }
            # Update yolo_state
            yolo_state['enabled'] = True
            yolo_state['model_path'] = args.yolo_model
            yolo_state['imgsz'] = args.yolo_imgsz
            yolo_state['conf'] = args.yolo_conf
            yolo_state['iou'] = args.yolo_iou
            yolo_state['max_det'] = args.yolo_max_det
            yolo_state['target_select'] = args.target_select
            yolo_state['selected_class'] = 'person' if det_type == 'yolo_person' else 'all'
        else:
            det_kwargs = {k: v for k, v in detector_config.items() if k != 'type'}
        _detector = create_detector(det_type, **det_kwargs)
        if hasattr(_detector, 'error') and _detector.error:
            yolo_state['error'] = _detector.error

    seq = 0
    win_start = time.monotonic()
    win_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            log_msg(f"[ERROR] Capture read failed at seq={seq}")
            time.sleep(0.05)
            continue

        seq += 1
        win_count += 1

        # Store latest raw frame (drop old)
        with _raw_lock:
            _latest_raw['frame'] = frame
            _latest_raw['seq'] = seq

        # FPS counter
        now = time.monotonic()
        elapsed = now - win_start
        if elapsed >= 1.0:
            perf_state['capture_fps'] = round(win_count / elapsed, 1)
            win_start = now
            win_count = 0

        # Recording (raw frame)
        if record_state['recording'] and record_state['record_dir']:
            fname = f"frame_{seq:06d}.jpg"
            fpath = os.path.join(record_state['record_dir'], fname)
            cv2.imwrite(fpath, frame)
            record_state['record_count'] += 1


# ---------------------------------------------------------------------------
# Thread 2: Detect — runs detection on latest raw frame
# ---------------------------------------------------------------------------

def detect_thread_fn(args):
    rw, rh = args.resize_width, args.resize_height
    det_interval = 1.0 / args.detect_fps if args.detect_fps > 0 else 0.0

    # Check if detector is YOLO-based
    is_yolo = detector_config['type'] in ('yolo', 'yolo_person', 'hog_person')

    win_start = time.monotonic()
    win_count = 0
    last_seq_seen = 0
    yolo_win_start = time.monotonic()
    yolo_win_count = 0

    while True:
        # Get latest raw frame
        with _raw_lock:
            raw = _latest_raw['frame']
            raw_seq = _latest_raw['seq']

        if raw is None:
            time.sleep(0.01)
            continue

        # Skip if we already processed this frame
        if raw_seq == last_seq_seen:
            time.sleep(0.002)
            continue
        last_seq_seen = raw_seq

        h, w = raw.shape[:2]

        # For YOLO: detect on original frame (or resize if resize_width specified)
        # For color/aruco/etc: resize for detection
        if is_yolo:
            # YOLO handles its own resize internally via imgsz
            det_frame = raw
            scale_x = 1.0
            scale_y = 1.0
        else:
            scale_x = w / rw
            scale_y = h / rh
            det_frame = cv2.resize(raw, (rw, rh))

        # Run detection
        with _detector_lock:
            det_inst = _detector
        det_t0 = time.monotonic()
        detections_raw = det_inst.detect(det_frame) if det_inst else []
        detect_ms = (time.monotonic() - det_t0) * 1000.0

        # Process results
        cx_out, cy_out = w / 2.0, h / 2.0
        err_x_out, err_y_out = 0.0, 0.0
        conf_out = 0.0
        status_out = "LOST"
        mask_frame = None
        class_name_out = ''
        class_id_out = -1
        selected_bbox = [0, 0, 0, 0]
        all_dets = []

        if detections_raw:
            det = detections_raw[0]
            cx_out = det['cx'] * scale_x
            cy_out = det['cy'] * scale_y
            err_x_out = cx_out - w / 2.0
            err_y_out = cy_out - h / 2.0
            conf_out = det['confidence']
            status_out = det.get('status', 'OK')
            class_name_out = det.get('class_name', '')
            class_id_out = det.get('class_id', -1)
            if 'mask' in det:
                mask_frame = det['mask']
            # Selected bbox in original frame coords
            bx1, by1, bx2, by2 = det['bbox']
            selected_bbox = [int(bx1 * scale_x), int(by1 * scale_y),
                             int(bx2 * scale_x), int(by2 * scale_y)]
            # All detections for display
            all_dets = det.get('detections', [])

        # Update target state
        with _target_lock:
            target_state['cx'] = round(cx_out, 1)
            target_state['cy'] = round(cy_out, 1)
            target_state['err_x'] = round(err_x_out, 1)
            target_state['err_y'] = round(err_y_out, 1)
            target_state['confidence'] = round(conf_out, 3)
            target_state['status'] = status_out
            target_state['bbox'] = selected_bbox
            target_state['class_name'] = class_name_out
            target_state['class_id'] = class_id_out

        # Update YOLO state
        if is_yolo:
            yolo_win_count += 1
            now_yolo = time.monotonic()
            yolo_elapsed = now_yolo - yolo_win_start
            if yolo_elapsed >= 1.0:
                yolo_state['yolo_fps'] = round(yolo_win_count / yolo_elapsed, 1)
                yolo_win_start = now_yolo
                yolo_win_count = 0
            yolo_state['infer_ms'] = round(detect_ms, 1)
            yolo_state['detection_count'] = len(all_dets)
            if det_inst and det_inst.error:
                yolo_state['error'] = det_inst.error

        # Draw overlays on a copy
        vis = raw.copy()
        cv2.drawMarker(vis, (w // 2, h // 2), (255, 255, 255),
                       cv2.MARKER_CROSS, 30, 1)

        if is_yolo and all_dets:
            # Draw all detections with thin boxes
            for d in all_dets:
                bx1, by1, bx2, by2 = d['bbox']
                sx1, sy1 = int(bx1 * scale_x), int(by1 * scale_y)
                sx2, sy2 = int(bx2 * scale_x), int(by2 * scale_y)
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (0, 200, 0), 1)
                label = f"{d.get('class_name', '')} {d['confidence']:.2f}"
                cv2.putText(vis, label, (sx1, sy1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

            # Draw selected target with thick box
            if status_out == 'OK':
                sx1, sy1, sx2, sy2 = selected_bbox
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (0, 255, 0), 3)
                cv2.drawMarker(vis, (int(cx_out), int(cy_out)),
                               (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                label = f"TARGET {class_name_out} {conf_out:.2f}"
                cv2.putText(vis, label, (sx1, sy1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            # Non-YOLO: draw all detections
            for det in detections_raw:
                bx1, by1, bx2, by2 = det['bbox']
                sx1, sy1 = int(bx1 * scale_x), int(by1 * scale_y)
                sx2, sy2 = int(bx2 * scale_x), int(by2 * scale_y)
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (0, 255, 0), 2)
                cv2.drawMarker(vis, (int(det['cx'] * scale_x), int(det['cy'] * scale_y)),
                               (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

        # TARGET LOST overlay
        if status_out == 'LOST' and is_yolo:
            cv2.putText(vis, "TARGET LOST", (w // 2 - 100, h // 2 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        now = time.monotonic()
        cap_fps_val = perf_state.get('capture_fps', 0)
        det_name = det_inst.name if det_inst else "none"
        info_lines = [
            f"detector: {det_name}",
            f"err_x={err_x_out:.1f}  err_y={err_y_out:.1f}",
            f"conf={conf_out:.3f}  status={status_out}",
            f"cap_fps={cap_fps_val:.1f}  detect={detect_ms:.1f}ms",
        ]
        if is_yolo:
            info_lines.append(f"class={class_name_out}  det_count={len(all_dets)}")
        for i, line in enumerate(info_lines):
            cv2.putText(vis, line, (10, 25 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Publish overlay
        with _overlay_lock:
            _latest_overlay['frame'] = vis
            _latest_overlay['mask'] = mask_frame
            _latest_overlay['seq'] = raw_seq

        # Perf stats
        win_count += 1
        elapsed = now - win_start
        if elapsed >= 1.0:
            perf_state['detect_fps'] = round(win_count / elapsed, 1)
            perf_state['detect_ms'] = round(detect_ms, 1)
            perf_state['loop_ms'] = round(elapsed / win_count * 1000, 1)
            win_start = now
            win_count = 0

        # Rate limit detection
        elapsed_det = time.monotonic() - det_t0
        sleep_time = det_interval - elapsed_det
        if sleep_time > 0:
            time.sleep(sleep_time)


# ---------------------------------------------------------------------------
# Thread 3: Serial — independent serial output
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
            cx = target_state['cx']
            cy = target_state['cy']
            ex = target_state['err_x']
            ey = target_state['err_y']
            conf = target_state['confidence']
            status = target_state['status']

        payload = (f"VT,{vt_seq},{cx:.1f},{cy:.1f},"
                   f"{ex:.1f},{ey:.1f},{conf:.3f},{status}")
        xor_val = 0
        for ch in payload:
            xor_val ^= ord(ch)
        vt_line = f"${payload},{xor_val:02X}\n"

        try:
            ser.write(vt_line.encode('ascii'))
            serial_state['serial_ok'] = True
        except Exception as e:
            serial_state['serial_ok'] = False
            log_msg(f"[WARNING] Serial write failed: {e}")

        vt_seq = (vt_seq + 1) & 0xFFFF

        elapsed = time.monotonic() - t0
        sleep_time = send_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


# ---------------------------------------------------------------------------
# MJPEG stream generator (runs in Flask request thread)
# ---------------------------------------------------------------------------

def _encode_preview_jpeg(overlay_frame, quality, pw, ph):
    """Resize and encode overlay to JPEG. Returns bytes or None."""
    if overlay_frame is None:
        return None
    resized = cv2.resize(overlay_frame, (pw, ph))
    t0 = time.monotonic()
    _, jpeg = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    jpeg_ms = (time.monotonic() - t0) * 1000.0
    perf_state['jpeg_ms'] = round(jpeg_ms, 1)
    return jpeg.tobytes()


def generate_mjpeg():
    """Yield MJPEG frames at preview_fps, re-encoding at preview resolution."""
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

            # Grab latest overlay
            with _overlay_lock:
                overlay = _latest_overlay['frame']
                overlay_seq = _latest_overlay['seq']

            if overlay is None:
                time.sleep(0.02)
                continue

            # Only re-encode if new frame
            if overlay_seq != last_seq_seen:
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

            # Rate limit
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
<title>Q6A Vision Debug Panel</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#111;color:#eee;font-family:'Segoe UI',Arial,sans-serif}
.header{background:#1a1a2e;padding:12px 20px;display:flex;align-items:center;gap:20px;border-bottom:2px solid #0f3460}
.header h1{color:#00ff88;font-size:20px}
.header .status{font-size:13px;color:#888}
.main{display:grid;grid-template-columns:1fr 360px;gap:0;min-height:calc(100vh - 52px)}
.video-area{position:relative;background:#000;display:flex;align-items:center;justify-content:center}
.video-area img{max-width:100%;max-height:calc(100vh - 52px)}
.sidebar{background:#1a1a2e;padding:15px;overflow-y:auto;max-height:calc(100vh - 52px)}
.section{margin-bottom:12px;background:#16213e;border-radius:8px;padding:12px}
.section h3{color:#00ff88;font-size:12px;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px}
.row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.row .label{color:#888}
.row .value{color:#fff;font-weight:600}
.row .value.ok{color:#00ff88}
.row .value.lost{color:#ff4444}
.slider-row{margin-bottom:6px}
.slider-row label{display:flex;justify-content:space-between;font-size:11px;color:#aaa;margin-bottom:2px}
.slider-row label span{color:#00ff88;font-weight:600}
input[type="range"]{width:100%;height:5px;-webkit-appearance:none;background:#333;border-radius:3px;outline:none}
input[type="range"]::-webkit-slider-thumb{-webkit-appearance:none;width:12px;height:12px;background:#00ff88;border-radius:50%;cursor:pointer}
.btn{display:inline-block;padding:5px 12px;border:none;border-radius:4px;cursor:pointer;font-size:11px;font-weight:600;margin:2px}
.btn-green{background:#00ff88;color:#111}
.btn-red{background:#ff4444;color:#fff}
.btn-blue{background:#0088ff;color:#fff}
.btn-gray{background:#444;color:#eee}
.btn:hover{opacity:.85}
.log-box{background:#0a0a1a;color:#0f0;font-family:monospace;font-size:10px;padding:6px;border-radius:4px;max-height:160px;overflow-y:auto;white-space:pre-wrap;word-break:break-all}
select{background:#333;color:#eee;border:1px solid #555;padding:3px 6px;border-radius:4px;font-size:12px}
</style>
</head>
<body>
<div class="header">
  <h1>Q6A Vision Debug Panel</h1>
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
      <h3>Detector</h3>
      <div class="row">
        <span class="label">Type</span>
        <select id="detType" onchange="changeDetector(this.value)">
          <option value="color">color</option>
          <option value="yolo_person">yolo_person</option>
          <option value="yolo">yolo</option>
          <option value="hog_person">hog_person</option>
          <option value="aruco">aruco</option>
          <option value="apriltag">apriltag</option>
          <option value="placeholder">placeholder</option>
        </select>
      </div>
    </div>

    <div class="section" id="yoloSection" style="display:none">
      <h3>YOLO <button class="btn btn-gray" onclick="resetYolo()">Reset</button></h3>
      <div class="row"><span class="label">model</span><span class="value" id="yModel">-</span></div>
      <div class="row"><span class="label">imgsz</span><span class="value" id="yImgsz">-</span></div>
      <div class="row"><span class="label">class</span><span class="value" id="yClass">-</span></div>
      <div class="row"><span class="label">infer_ms</span><span class="value" id="yInferMs">-</span></div>
      <div class="row"><span class="label">yolo_fps</span><span class="value" id="yFps">-</span></div>
      <div class="row"><span class="label">detections</span><span class="value" id="yDetCount">-</span></div>
      <div class="row" id="yoloErrorRow" style="display:none"><span class="label" style="color:#ff4444">error</span><span class="value lost" id="yError">-</span></div>
      <div class="slider-row"><label>conf <span id="v_y_conf">0.35</span></label><input type="range" min="10" max="90" id="s_y_conf" oninput="onYolo()"></div>
      <div class="slider-row"><label>imgsz <span id="v_y_imgsz">320</span></label><input type="range" min="160" max="640" step="32" id="s_y_imgsz" oninput="onYolo()"></div>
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
      <h3>Performance</h3>
      <div class="row"><span class="label">capture_fps</span><span class="value" id="pCapFps">-</span></div>
      <div class="row"><span class="label">detect_fps</span><span class="value" id="pDetFps">-</span></div>
      <div class="row"><span class="label">stream_fps</span><span class="value" id="pStrFps">-</span></div>
      <div class="row"><span class="label">detect_ms</span><span class="value" id="pDetMs">-</span></div>
      <div class="row"><span class="label">jpeg_ms</span><span class="value" id="pJpegMs">-</span></div>
      <div class="row"><span class="label">preview</span><span class="value" id="pPreview">-</span></div>
      <div class="row"><span class="label">jpeg_quality</span><span class="value" id="pJq">-</span></div>
      <div class="row"><span class="label">clients</span><span class="value" id="pClients">-</span></div>
    </div>

    <div class="section">
      <h3>Serial</h3>
      <div class="row"><span class="label">serial_ok</span><span class="value" id="sOk">-</span></div>
      <div class="row"><span class="label">serial_port</span><span class="value" id="sPort">-</span></div>
      <div class="row"><span class="label">send_rate</span><span class="value" id="sRate">-</span></div>
    </div>

    <div class="section" id="hsvSection">
      <h3>HSV Parameters <button class="btn btn-gray" onclick="resetHSV()">Reset</button></h3>
      <div class="slider-row"><label>h_min <span id="v_h_min">0</span></label><input type="range" min="0" max="179" id="s_h_min" oninput="onHSV()"></div>
      <div class="slider-row"><label>h_max <span id="v_h_max">10</span></label><input type="range" min="0" max="179" id="s_h_max" oninput="onHSV()"></div>
      <div class="slider-row"><label>s_min <span id="v_s_min">120</span></label><input type="range" min="0" max="255" id="s_s_min" oninput="onHSV()"></div>
      <div class="slider-row"><label>s_max <span id="v_s_max">255</span></label><input type="range" min="0" max="255" id="s_s_max" oninput="onHSV()"></div>
      <div class="slider-row"><label>v_min <span id="v_v_min">100</span></label><input type="range" min="0" max="255" id="s_v_min" oninput="onHSV()"></div>
      <div class="slider-row"><label>v_max <span id="v_v_max">255</span></label><input type="range" min="0" max="255" id="s_v_max" oninput="onHSV()"></div>
      <div class="slider-row"><label>min_area <span id="v_min_area">200</span></label><input type="range" min="10" max="5000" id="s_min_area" oninput="onHSV()"></div>
    </div>

    <div class="section">
      <h3>Actions</h3>
      <button class="btn btn-green" onclick="doSnapshot()">Save Snapshot</button>
      <button class="btn btn-green" onclick="doMaskSnapshot()">Save Mask</button>
      <button class="btn btn-blue" onclick="doStartRecord()">Start Record</button>
      <button class="btn btn-red" onclick="doStopRecord()">Stop Record</button>
      <button class="btn btn-gray" onclick="doDownload()">Download Last</button>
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
function poll(){
  fetch('/api/status').then(r=>r.json()).then(d=>{
    document.getElementById('headerStatus').textContent=
      `${d.camera.device} | ${d.camera.resolution} | cap=${d.perf.capture_fps} det=${d.perf.detect_fps} str=${d.perf.stream_fps}`;
    document.getElementById('camDevice').textContent=d.camera.device;
    document.getElementById('camRes').textContent=d.camera.resolution;
    document.getElementById('camFourcc').textContent=d.camera.fourcc;
    document.getElementById('camFps').textContent=d.camera.actual_fps;
    document.getElementById('tCx').textContent=d.target.cx;
    document.getElementById('tCy').textContent=d.target.cy;
    document.getElementById('tEx').textContent=d.target.err_x;
    document.getElementById('tEy').textContent=d.target.err_y;
    document.getElementById('tConf').textContent=d.target.confidence;
    document.getElementById('tClass').textContent=d.target.class_name||'-';
    let st=document.getElementById('tStatus');
    st.textContent=d.target.status;
    st.className='value '+(d.target.status==='OK'?'ok':'lost');
    document.getElementById('pCapFps').textContent=d.perf.capture_fps;
    document.getElementById('pDetFps').textContent=d.perf.detect_fps;
    document.getElementById('pStrFps').textContent=d.perf.stream_fps;
    document.getElementById('pDetMs').textContent=d.perf.detect_ms;
    document.getElementById('pJpegMs').textContent=d.perf.jpeg_ms;
    document.getElementById('pPreview').textContent=d.preview.width+'x'+d.preview.height+'@'+d.preview.fps;
    document.getElementById('pJq').textContent=d.preview.jpeg_quality;
    document.getElementById('pClients').textContent=d.preview.client_count;
    let sk=document.getElementById('sOk');
    sk.textContent=d.serial.serial_ok?'True':'False';
    sk.className='value '+(d.serial.serial_ok?'ok':'lost');
    document.getElementById('sPort').textContent=d.serial.serial_port||'none';
    document.getElementById('sRate').textContent=d.serial.send_rate;
    document.getElementById('detType').value=d.detector.type;
    let isColor=d.detector.type==='color';
    let isYolo=['yolo','yolo_person','hog_person'].includes(d.detector.type);
    document.getElementById('hsvSection').style.display=isColor?'block':'none';
    document.getElementById('yoloSection').style.display=isYolo?'block':'none';
    if(isYolo){
      document.getElementById('yModel').textContent=d.yolo.model_path?d.yolo.model_path.split('/').pop():'-';
      document.getElementById('yImgsz').textContent=d.yolo.imgsz;
      document.getElementById('yClass').textContent=d.yolo.selected_class||'all';
      document.getElementById('yInferMs').textContent=d.yolo.infer_ms;
      document.getElementById('yFps').textContent=d.yolo.yolo_fps;
      document.getElementById('yDetCount').textContent=d.yolo.detection_count;
      if(d.yolo.error){
        document.getElementById('yoloErrorRow').style.display='flex';
        document.getElementById('yError').textContent=d.yolo.error;
      }
    }
  }).catch(()=>{});
}
function loadConfig(){
  fetch('/api/config').then(r=>r.json()).then(d=>{
    document.getElementById('s_h_min').value=d.h_min;
    document.getElementById('s_h_max').value=d.h_max;
    document.getElementById('s_s_min').value=d.s_min;
    document.getElementById('s_s_max').value=d.s_max;
    document.getElementById('s_v_min').value=d.v_min;
    document.getElementById('s_v_max').value=d.v_max;
    document.getElementById('s_min_area').value=d.min_area;
    updateLabels();
  });
}
function updateLabels(){
  ['h_min','h_max','s_min','s_max','v_min','v_max','min_area'].forEach(k=>{
    document.getElementById('v_'+k).textContent=document.getElementById('s_'+k).value;
  });
}
function onHSV(){updateLabels();clearTimeout(hsvTimer);hsvTimer=setTimeout(sendHSV,300);}
function sendHSV(){
  let cfg={};
  ['h_min','h_max','s_min','s_max','v_min','v_max','min_area'].forEach(k=>{cfg[k]=parseInt(document.getElementById('s_'+k).value);});
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});
}
function resetHSV(){
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({reset:true})}).then(()=>loadConfig());
}
function changeDetector(t){
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({type:t})});
}
let yoloTimer=null;
function onYolo(){
  document.getElementById('v_y_conf').textContent=document.getElementById('s_y_conf').value;
  document.getElementById('v_y_imgsz').textContent=document.getElementById('s_y_imgsz').value;
  clearTimeout(yoloTimer);
  yoloTimer=setTimeout(sendYolo,300);
}
function sendYolo(){
  let cfg={
    conf:parseFloat(document.getElementById('s_y_conf').value)/100,
    imgsz:parseInt(document.getElementById('s_y_imgsz').value)
  };
  fetch('/api/yolo_config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});
}
function resetYolo(){
  fetch('/api/yolo_config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({conf:0.35,imgsz:320,iou:0.45})}).then(()=>{
    document.getElementById('s_y_conf').value=35;
    document.getElementById('s_y_imgsz').value=320;
    document.getElementById('v_y_conf').textContent='0.35';
    document.getElementById('v_y_imgsz').textContent='320';
  });
}
function doSnapshot(){fetch('/api/snapshot',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.message;});}
function doMaskSnapshot(){fetch('/api/snapshot',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({type:'mask'})}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.message;});}
function doStartRecord(){fetch('/api/start_record',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.message;});}
function doStopRecord(){fetch('/api/stop_record',{method:'POST'}).then(r=>r.json()).then(d=>{document.getElementById('actionResult').textContent=d.message;});}
function doDownload(){window.open('/api/snapshot?download=1','_blank');}
function refreshLogs(){fetch('/api/logs').then(r=>r.json()).then(d=>{document.getElementById('logBox').textContent=d.logs.join('\n');let lb=document.getElementById('logBox');lb.scrollTop=lb.scrollHeight;});}
loadConfig();setInterval(poll,500);setInterval(refreshLogs,3000);refreshLogs();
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
    return Response(generate_mjpeg(),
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
        'serial': dict(serial_state),
        'detector': {'type': detector_config['type']},
        'yolo': dict(yolo_state),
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
            'h_min': 0, 'h_max': 10,
            's_min': 120, 's_max': 255,
            'v_min': 100, 'v_max': 255,
            'min_area': 200,
        })
        with _detector_lock:
            if isinstance(_detector, ColorBlobDetector):
                _detector.reset_defaults()
        log_msg("[CONFIG] HSV reset to defaults")
        return jsonify({'ok': True, 'message': 'HSV reset to defaults'})

    if 'type' in data and data['type'] != detector_config['type']:
        new_type = data['type']
        detector_config['type'] = new_type
        with _detector_lock:
            det_kwargs = {k: v for k, v in detector_config.items() if k != 'type'}
            _detector = create_detector(new_type, **det_kwargs)
        log_msg(f"[CONFIG] Detector changed to: {new_type}")
        return jsonify({'ok': True, 'message': f'Detector changed to {new_type}'})

    hsv_keys = ['h_min', 'h_max', 's_min', 's_max', 'v_min', 'v_max', 'min_area']
    changed = False
    for k in hsv_keys:
        if k in data:
            val = int(data[k])
            if detector_config.get(k) != val:
                detector_config[k] = val
                changed = True

    if changed:
        with _detector_lock:
            if isinstance(_detector, ColorBlobDetector):
                _detector.update_hsv(**{k: data[k] for k in hsv_keys if k in data})
        log_msg(f"[CONFIG] HSV updated")

    return jsonify({'ok': True})


@app.route('/api/yolo_config', methods=['POST'])
def api_yolo_config_post():
    """Update YOLO runtime parameters (no model reload)."""
    data = request.get_json(force=True)
    allowed_keys = ['conf', 'iou', 'imgsz', 'max_det', 'target_select']
    changed = False

    with _detector_lock:
        if not isinstance(_detector, (YoloDetector, YoloPersonDetector)):
            return jsonify({'ok': False, 'message': 'Detector is not YOLO-based'})

        for k in allowed_keys:
            if k in data:
                val = data[k]
                if k in ('imgsz', 'max_det'):
                    val = int(val)
                elif k in ('conf', 'iou'):
                    val = float(val)
                if yolo_state.get(k) != val:
                    yolo_state[k] = val
                    changed = True

        if changed:
            _detector.update_params(**{k: data[k] for k in allowed_keys if k in data})
            log_msg(f"[YOLO] Config updated: { {k: data[k] for k in allowed_keys if k in data} }")

    return jsonify({'ok': True})


@app.route('/api/snapshot', methods=['GET', 'POST'])
def api_snapshot():
    snap_dir = os.path.expanduser("~/q6a_vision_setup/logs/web_snapshots")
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

    filename = f"{prefix}_{ts}.jpg"
    filepath = os.path.join(snap_dir, filename)
    cv2.imwrite(filepath, img)
    record_state['last_snapshot'] = filepath
    log_msg(f"[SNAPSHOT] Saved {filepath}")

    if request.args.get('download'):
        from flask import send_file
        import io
        _, buf = cv2.imencode('.jpg', img)
        return send_file(io.BytesIO(buf.tobytes()), mimetype='image/jpeg',
                         as_attachment=True, download_name=filename)

    return jsonify({'ok': True, 'message': f'Saved: {filename}', 'path': filepath})


@app.route('/api/start_record', methods=['POST'])
def api_start_record():
    if record_state['recording']:
        return jsonify({'ok': False, 'message': 'Already recording'})
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rec_dir = os.path.expanduser(f"~/q6a_vision_setup/dataset/record_{ts}")
    os.makedirs(rec_dir, exist_ok=True)
    record_state['recording'] = True
    record_state['record_dir'] = rec_dir
    record_state['record_count'] = 0
    log_msg(f"[RECORD] Started: {rec_dir}")
    return jsonify({'ok': True, 'message': f'Recording to {os.path.basename(rec_dir)}'})


@app.route('/api/stop_record', methods=['POST'])
def api_stop_record():
    if not record_state['recording']:
        return jsonify({'ok': False, 'message': 'Not recording'})
    record_state['recording'] = False
    count = record_state['record_count']
    rec_dir = record_state['record_dir']
    log_msg(f"[RECORD] Stopped: {count} frames in {rec_dir}")
    return jsonify({'ok': True, 'message': f'Stopped: {count} frames saved'})


@app.route('/api/logs')
def api_logs():
    return jsonify({'logs': list(log_buffer)})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global preview_cfg

    parser = argparse.ArgumentParser(description="Q6A Web Debug Panel")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default=None)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--resize-width", type=int, default=640)
    parser.add_argument("--resize-height", type=int, default=360)
    parser.add_argument("--detector", default="color",
                        choices=["placeholder", "color", "aruco", "apriltag",
                                 "yolo", "yolo_person", "hog_person"])
    parser.add_argument("--serial", default=None)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--send-rate", type=float, default=30.0)
    # Preview / latency options
    parser.add_argument("--preview-width", type=int, default=640)
    parser.add_argument("--preview-height", type=int, default=360)
    parser.add_argument("--preview-fps", type=int, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=70)
    parser.add_argument("--low-latency", action="store_true",
                        help="Set preview to 640x360@15fps q65 for lowest latency")
    parser.add_argument("--detect-fps", type=int, default=30,
                        help="Detection loop target FPS")
    parser.add_argument("--capture-buffer-size", type=int, default=1,
                        help="OpenCV capture buffer size (1 = lowest latency)")
    # YOLO options
    parser.add_argument("--yolo-model", default=None,
                        help="YOLO model path (default: ~/q6a_vision_setup/models/yolov8n.pt)")
    parser.add_argument("--yolo-imgsz", type=int, default=320,
                        help="YOLO inference image size (default: 320)")
    parser.add_argument("--yolo-conf", type=float, default=0.35,
                        help="YOLO confidence threshold (default: 0.35)")
    parser.add_argument("--yolo-iou", type=float, default=0.45,
                        help="YOLO IoU threshold (default: 0.45)")
    parser.add_argument("--yolo-max-det", type=int, default=10,
                        help="YOLO max detections (default: 10)")
    parser.add_argument("--yolo-detect-fps", type=float, default=5.0,
                        help="YOLO detection target FPS (default: 5)")
    parser.add_argument("--target-select", default="largest",
                        choices=["largest", "center"],
                        help="Target selection method (default: largest)")
    parser.add_argument("--download-model", action="store_true", default=True,
                        help="Allow downloading YOLO model if not found (default: True)")
    parser.add_argument("--no-download-model", dest="download_model",
                        action="store_false",
                        help="Disable auto-downloading YOLO model")
    args = parser.parse_args()

    # Set YOLO model default
    if args.yolo_model is None:
        args.yolo_model = os.path.expanduser("~/q6a_vision_setup/models/yolov8n.pt")

    # For YOLO detectors, use yolo-detect-fps instead of detect-fps
    if args.detector in ('yolo', 'yolo_person', 'hog_person'):
        args.detect_fps = args.yolo_detect_fps

    # Low-latency overrides
    if args.low_latency:
        args.preview_width = 640
        args.preview_height = 360
        args.preview_fps = 15
        args.jpeg_quality = 65

    preview_cfg['width'] = args.preview_width
    preview_cfg['height'] = args.preview_height
    preview_cfg['fps'] = args.preview_fps
    preview_cfg['jpeg_quality'] = args.jpeg_quality

    detector_config['type'] = args.detector

    log_msg("[START] Q6A Web Debug Panel")
    log_msg(f"[START] http://{args.host}:{args.port}/")
    log_msg(f"[START] preview={args.preview_width}x{args.preview_height}@{args.preview_fps} "
            f"jpeg_q={args.jpeg_quality} detect_fps={args.detect_fps}")

    # Start threads
    threading.Thread(target=capture_thread_fn, args=(args,), daemon=True, name="capture").start()
    threading.Thread(target=detect_thread_fn, args=(args,), daemon=True, name="detect").start()
    threading.Thread(target=serial_thread_fn, args=(args,), daemon=True, name="serial").start()

    time.sleep(2)
    if camera_state['error']:
        log_msg(f"[WARNING] Camera error: {camera_state['error']}")

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
