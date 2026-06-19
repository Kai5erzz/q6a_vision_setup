# 如何添加 Web 调试界面

## 解决什么问题

当你需要在浏览器中实时查看摄像头画面、检测结果和系统状态时，
按照本指南添加 Web 调试界面。

## 最小可运行示例

```python
import sys, os
sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

import cv2
import threading
from vision_framework.web.mjpeg import MjpegStream
from vision_framework.web.dashboard import create_dashboard_app
from vision_framework.detection.yellow_block import YellowBlockDetector
from vision_framework.utils.draw import draw_yellow_overlay

# 1. 创建组件
detector = YellowBlockDetector()
stream = MjpegStream()

app = create_dashboard_app(
    stream,
    get_status=lambda: {'detector': detector.name, 'fps': 30},
    title="我的视觉调试面板")

# 2. 摄像头采集线程
def capture_loop():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret: continue

        result = detector.detect(frame)
        vis = draw_yellow_overlay(frame, result.to_dict())
        stream.update_frame(vis)

t = threading.Thread(target=capture_loop, daemon=True)
t.start()

# 3. 启动 Flask
app.run(host="0.0.0.0", port=8094)
```

## 输出 MJPEG 流

```python
from vision_framework.web.mjpeg import MjpegStream

stream = MjpegStream(quality=80)

# 在采集线程中更新帧
stream.update_frame(frame)

# Flask 路由
@app.route('/video_feed')
def video_feed():
    return Response(stream.generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')
```

## 暴露检测结果 JSON API

```python
from flask import jsonify

@app.route('/api/status')
def api_status():
    result = detector.current_result
    return jsonify({
        'ok': result.ok,
        'target_x': result.target_x,
        'target_y': result.target_y,
        'confidence': result.confidence,
    })
```

## 添加快照功能

```python
@app.route('/api/snapshot')
def api_snapshot():
    frame = stream.current_frame  # 获取当前帧
    _, jpeg = cv2.imencode('.jpg', frame)
    return Response(jpeg.tobytes(), mimetype='image/jpeg')
```

## 显示 FPS、串口计数、置信度

```python
from vision_framework.utils.fps import FpsCounter

fps_counter = FpsCounter()
serial_tx_count = 0

def get_status():
    return {
        'fps': fps_counter.fps,
        'serial_tx': serial_tx_count,
        'confidence': last_confidence,
    }

app = create_dashboard_app(stream, get_status=get_status)
```

## 自定义 Web 页面

```python
@app.route('/')
def index():
    return """
    <html>
    <body>
        <h1>我的视觉面板</h1>
        <img src="/video_feed" />
        <div id="status"></div>
        <script>
            setInterval(() => {
                fetch('/api/status')
                    .then(r => r.json())
                    .then(d => {
                        document.getElementById('status').innerHTML =
                            `FPS: ${d.fps} | 置信度: ${d.confidence}`;
                    });
            }, 1000);
        </script>
    </body>
    </html>
    """
```

## 运行方式

```bash
cd ~/q6a_vision_setup
source venv/bin/activate
python apps/yellow_block/app.py --web-port 8094
```

浏览器访问：`http://<Q6A_IP>:8094`

## 常见错误

| 错误 | 原因 | 解决 |
|------|------|------|
| 页面空白 | 没有更新帧 | 确保调用了 `stream.update_frame()` |
| 画面卡顿 | MJPEG 编码太慢 | 降低 quality 或分辨率 |
| 无法访问 | 防火墙或绑定地址 | 用 `0.0.0.0` 而不是 `127.0.0.1` |
| Flask 报错 | 端口被占用 | 换一个端口或杀掉占用进程 |
