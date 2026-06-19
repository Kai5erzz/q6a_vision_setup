"""
Web 调试面板基础组件。

提供通用的 Flask 路由和 API 端点。
"""

import time
import json
from flask import Flask, Response, jsonify, request


def create_dashboard_app(stream, get_status=None, get_config=None,
                         set_config=None, title="Vision Dashboard"):
    """创建 Flask 调试面板应用。

    Args:
        stream:      MjpegStream 实例
        get_status:  获取状态的回调函数 -> dict
        get_config:  获取配置的回调函数 -> dict
        set_config:  设置配置的回调函数 (new_config) -> None
        title:       页面标题

    Returns:
        Flask 应用实例。
    """
    app = Flask(__name__)
    _start_time = time.time()

    @app.route('/')
    def index():
        return f"""<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <style>
        body {{ font-family: monospace; background: #1a1a1a; color: #0f0; margin: 20px; }}
        img {{ border: 1px solid #333; max-width: 100%; }}
        .info {{ margin: 10px 0; padding: 10px; background: #222; }}
        .status {{ color: #0f0; }}
        .error {{ color: #f00; }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <div class="info">
        <div id="status">加载中...</div>
    </div>
    <img src="/video_feed" />
    <script>
        setInterval(() => {{
            fetch('/api/status').then(r => r.json()).then(d => {{
                document.getElementById('status').innerHTML =
                    Object.entries(d).map(([k,v]) => `<span class="status">${{k}}: ${{v}}</span>`).join(' | ');
            }}).catch(e => {{
                document.getElementById('status').innerHTML = '<span class="error">连接失败</span>';
            }});
        }}, 1000);
    </script>
</body>
</html>"""

    @app.route('/video_feed')
    def video_feed():
        return Response(stream.generate(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/api/status')
    def api_status():
        if get_status:
            return jsonify(get_status())
        return jsonify({
            'uptime': round(time.time() - _start_time, 1),
        })

    @app.route('/api/config', methods=['GET'])
    def api_get_config():
        if get_config:
            return jsonify(get_config())
        return jsonify({})

    @app.route('/api/config', methods=['POST'])
    def api_set_config():
        if set_config:
            data = request.get_json(force=True)
            set_config(data)
            return jsonify({'ok': True})
        return jsonify({'error': 'config not supported'}), 400

    @app.route('/api/snapshot')
    def api_snapshot():
        with stream._lock:
            frame = stream._frame
        if frame is None:
            return jsonify({'error': 'no frame'}), 404
        return Response(frame, mimetype='image/jpeg')

    return app
