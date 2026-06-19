"""
MJPEG 流生成器。

用于 Flask Web 预览。
"""

import cv2
import threading


class MjpegStream:
    """MJPEG 流生成器。

    用法：
        stream = MjpegStream()

        # 在检测线程中更新帧
        stream.update_frame(frame)

        # Flask 路由
        @app.route('/video_feed')
        def video_feed():
            return Response(stream.generate(),
                          mimetype='multipart/x-mixed-replace; boundary=frame')
    """

    def __init__(self, quality=80):
        self.quality = quality
        self._frame = None
        self._lock = threading.Lock()

    def update_frame(self, frame):
        """更新当前帧（线程安全）。"""
        _, jpeg = cv2.imencode(
            '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        with self._lock:
            self._frame = jpeg.tobytes()

    def generate(self):
        """生成 MJPEG 流（用于 Flask Response）。"""
        while True:
            with self._lock:
                frame = self._frame
            if frame is None:
                import time
                time.sleep(0.05)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   frame + b'\r\n')
