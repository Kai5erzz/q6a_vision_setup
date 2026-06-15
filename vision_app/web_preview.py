#!/usr/bin/env python3
"""
MJPEG Web Preview for Q6A Vision Setup.
Flask-based web server for remote camera viewing.
"""

import argparse
import sys
import os
import time
import threading
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import open_camera, fourcc_str

from flask import Flask, Response, render_template_string
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Global state
camera_info = {
    'device': 'Unknown',
    'resolution': 'Unknown',
    'fps': 0,
    'fourcc': 'Unknown',
    'frame_count': 0,
    'start_time': time.time(),
    'error': None
}

current_frame = None
frame_lock = threading.Lock()


def capture_thread(args):
    """Background thread to capture frames."""
    global current_frame, camera_info

    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
    
    if cap is None:
        camera_info['error'] = 'Failed to open camera'
        return

    camera_info['device'] = dev_path or 'Unknown'
    camera_info['resolution'] = f"{w}x{h}"
    camera_info['fps'] = fps
    camera_info['fourcc'] = args.fourcc
    camera_info['start_time'] = time.time()

    print(f"[INFO] Capture started: {dev_path} {w}x{h}@{fps}")

    while True:
        ret, frame = cap.read()
        if not ret:
            camera_info['error'] = 'Frame read failed'
            time.sleep(0.1)
            continue

        camera_info['frame_count'] += 1
        camera_info['error'] = None

        # Encode to JPEG
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        
        with frame_lock:
            current_frame = jpeg.tobytes()


def generate_mjpeg():
    """Generate MJPEG stream."""
    while True:
        with frame_lock:
            frame = current_frame
        if frame is None:
            time.sleep(0.1)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.033)  # ~30fps


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Q6A Vision Preview</title>
    <style>
        body { background: #1a1a1a; color: #fff; font-family: Arial; text-align: center; margin: 20px; }
        h1 { color: #00ff00; }
        .info { background: #333; padding: 15px; border-radius: 8px; margin: 20px auto; max-width: 800px; }
        .info p { margin: 5px 0; }
        .label { color: #aaa; }
        .value { color: #00ff00; font-weight: bold; }
        img { max-width: 100%; border: 2px solid #444; border-radius: 8px; }
        .error { color: #ff4444; font-weight: bold; }
    </style>
</head>
<body>
    <h1>Q6A Vision Preview</h1>
    <div class="info">
        <p><span class="label">Device: </span><span class="value">{{ device }}</span></p>
        <p><span class="label">Resolution: </span><span class="value">{{ resolution }}</span></p>
        <p><span class="label">FPS: </span><span class="value">{{ fps }}</span></p>
        <p><span class="label">FOURCC: </span><span class="value">{{ fourcc }}</span></p>
        <p><span class="label">Frames: </span><span class="value">{{ frame_count }}</span></p>
        <p><span class="label">Uptime: </span><span class="value">{{ uptime }}s</span></p>
        {% if error %}
        <p class="error">Error: {{ error }}</p>
        {% endif %}
    </div>
    <img src="/stream" />
</body>
</html>
"""


@app.route('/')
def index():
    uptime = int(time.time() - camera_info['start_time'])
    return render_template_string(HTML_TEMPLATE,
                                  device=camera_info['device'],
                                  resolution=camera_info['resolution'],
                                  fps=camera_info['fps'],
                                  fourcc=camera_info['fourcc'],
                                  frame_count=camera_info['frame_count'],
                                  uptime=uptime,
                                  error=camera_info['error'])


@app.route('/stream')
def stream():
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


def main():
    parser = argparse.ArgumentParser(description="MJPEG Web Preview")
    parser.add_argument("--host", default="0.0.0.0", help="Host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Port (default: 8080)")
    parser.add_argument("--device", default=None, help="Camera device (default: auto-detect)")
    parser.add_argument("--fourcc", default="MJPG", help="FOURCC format (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    args = parser.parse_args()

    # Start capture thread
    t = threading.Thread(target=capture_thread, args=(args,), daemon=True)
    t.start()

    # Wait for camera to initialize
    time.sleep(2)

    print(f"[INFO] Starting web server on http://{args.host}:{args.port}")
    print(f"[INFO] Open http://localhost:{args.port} in browser")

    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
