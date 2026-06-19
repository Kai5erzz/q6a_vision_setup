#!/usr/bin/env python3
"""
黄色色块检测应用。

基于 vision_framework 的黄色色块追踪，支持 Web 预览和串口输出。
Web 界面与旧版 yellow_tracker_serial_hs.py 保持一致。

用法：
    python apps/yellow_block/app.py
    python apps/yellow_block/app.py --device /dev/video2 --port /dev/ttyMSM0
"""

import argparse
import sys
import os
import struct
import time
import threading
from datetime import datetime

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.detection.yellow_block import YellowBlockDetector
from vision_framework.detection.base import DetectionResult
from vision_framework.utils.draw import draw_yellow_overlay
from vision_framework.utils.fps import FpsCounter
from vision_framework.comm.protocol import encode_frame

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 共享状态（与旧版一致）
# ---------------------------------------------------------------------------

_running = True
_frame_data = {'frame': None, 'seq': 0, 'ts': 0.0}
_frame_lock = threading.Lock()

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


# ---------------------------------------------------------------------------
# 摄像头采集线程
# ---------------------------------------------------------------------------

def capture_thread_fn(args):
    global _frame_data

    from vision_framework.camera.camera_utils import open_camera
    cap, dev, name, w, h, actual_fps = open_camera(
        device=args.device, fourcc="MJPG",
        width=args.width, height=args.height, fps=args.fps)

    if cap is None:
        log_msg("[ERROR] 无法打开摄像头")
        return

    stats['camera'] = f"{dev} ({name}) {w}x{h} {actual_fps:.0f}fps"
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
    log_msg("[CAMERA] Released camera.")


# ---------------------------------------------------------------------------
# 检测 + 串口发送线程
# ---------------------------------------------------------------------------

def detect_send_thread_fn(args, detector):
    global _frame_data

    # 串口
    serial_link = None
    if args.port:
        try:
            from vision_framework.comm.serial_link import SerialLink
            serial_link = SerialLink(args.port, args.baud)
            serial_link.open()
            stats['serial'] = f"{args.port} @ {args.baud}"
            stats['serial_ok'] = True
            log_msg(f"[SERIAL] 已打开 {args.port} @ {args.baud}")
        except Exception as e:
            stats['serial'] = f"{args.port} FAILED"
            stats['serial_ok'] = False
            log_msg(f"[ERROR] 无法打开串口 {args.port}: {e}")

    send_interval = 1.0 / args.send_rate if args.send_rate > 0 else 0.0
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

        # 检测
        t0 = time.monotonic()
        result = detector.detect(frame)
        detect_ms = (time.monotonic() - t0) * 1000.0
        stats['detect_ms'] = round(detect_ms, 2)

        fps_counter.tick()

        # 绘制叠加层
        vis = draw_yellow_overlay(frame, result.to_dict() if isinstance(result, DetectionResult) else result,
                                    capture_fps=stats['capture_fps'], send_hz=stats['send_hz'])

        with _overlay_lock:
            _overlay_data['frame'] = vis
            _overlay_data['mask'] = detector.last_mask
            _overlay_data['seq'] = frame_seq

        # 更新 stats
        if result.ok:
            err_x = result.extra.get('err_x', 0)
            err_y = result.extra.get('err_y', 0)
            area = result.extra.get('area', 0)
            bbox = result.bbox
            stats['target_valid'] = True
            stats['cx'] = round(result.target_x, 1)
            stats['cy'] = round(result.target_y, 1)
            stats['w'] = bbox[2] - bbox[0] if bbox else 0
            stats['h'] = bbox[3] - bbox[1] if bbox else 0
            stats['err_x'] = round(err_x, 1)
            stats['err_y'] = round(err_y, 1)
            stats['area_px'] = round(area, 0)
            stats['confidence'] = round(result.confidence, 3)
        else:
            stats['target_valid'] = False
            stats['cx'] = -1
            stats['cy'] = -1
            stats['w'] = 0
            stats['h'] = 0
            stats['err_x'] = 0
            stats['err_y'] = 0
            stats['area_px'] = 0
            stats['confidence'] = 0

        # 串口发送
        if serial_link and result.ok:
            err_x = result.extra.get('err_x', 0.0)
            err_y = result.extra.get('err_y', 0.0)
            # payload: msg_id(1) + err_x(f32) + err_y(f32) + conf(f32)
            payload = struct.pack("<Bfff", 0x10,
                                  err_x, err_y,
                                  result.confidence)
            try:
                serial_link.send_payload(payload)
                stats['serial_ok'] = True
            except Exception as e:
                stats['serial_ok'] = False
                if seq % 100 == 0:
                    log_msg(f"[WARN] 串口写入失败: {e}")

        seq = (seq + 1) & 0xFFFF
        stats['packets_sent'] += 1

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

    if serial_link:
        serial_link.close()
        log_msg("[SERIAL] 已关闭串口。")


# ---------------------------------------------------------------------------
# MJPEG 生成器
# ---------------------------------------------------------------------------

_client_count = 0
_client_lock = threading.Lock()


def generate_mjpeg(overlay_key='frame'):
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
# 统计线程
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
# Flask Web 服务器（与旧版 yellow_tracker_serial_hs.py 样式一致）
# ---------------------------------------------------------------------------

def web_thread_fn(args):
    from flask import Flask, Response, jsonify, render_template_string
    from flask_cors import CORS

    app = Flask(__name__)
    CORS(app)

    HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Yellow Block Tracker</title>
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
<h1>Yellow Block Tracker</h1>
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

fps_counter = FpsCounter()


def main():
    global _running

    import signal
    def signal_handler(sig, frame):
        global _running
        _running = False
        print("\n[STOP] Shutting down...", flush=True)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    parser = argparse.ArgumentParser(description="黄色色块检测应用")
    parser.add_argument("--device", default=None, help="摄像头设备路径")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=400)
    parser.add_argument("--port", default=None, help="串口设备路径")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--send-rate", type=int, default=0, help="串口发送频率 Hz (0=不限速)")
    parser.add_argument("--web-port", type=int, default=8094, help="Web 端口")
    args = parser.parse_args()

    detector = YellowBlockDetector()

    print(f"[START] Yellow Block Tracker")
    print(f"  Camera: {args.device or 'auto'} {args.width}x{args.height}@{args.fps}fps")
    print(f"  Serial: {args.port or 'disabled'} @ {args.baud}")
    print(f"  Send rate: {args.send_rate} Hz")
    print(f"  Web: http://0.0.0.0:{args.web_port}/")
    print()

    # 启动采集线程
    threading.Thread(target=capture_thread_fn, args=(args,),
                     daemon=True, name="capture").start()
    # 启动检测+发送线程
    threading.Thread(target=detect_send_thread_fn, args=(args, detector),
                     daemon=True, name="detect_send").start()
    # 启动统计线程
    threading.Thread(target=stats_thread_fn,
                     daemon=True, name="stats").start()
    # Flask 在守护线程（与旧版一致）
    threading.Thread(target=web_thread_fn, args=(args,),
                     daemon=True, name="web").start()

    time.sleep(1.5)
    if stats['camera']:
        log_msg(f"[READY] Camera OK. Serial {'OK' if stats['serial_ok'] else 'FAIL'}.")

    # 主线程等待退出信号（Ctrl+C 能正常打断）
    while _running:
        time.sleep(0.3)

    time.sleep(0.5)
    print("[DONE] Exited cleanly.", flush=True)


if __name__ == "__main__":
    main()
