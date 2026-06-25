import threading
import time

import cv2


class MjpegStream:
    def __init__(self, quality: int = 80, max_fps: float = 30.0,
                 scale: float = 1.0, encode_without_clients: bool = False):
        self.quality = max(10, min(95, int(quality)))
        self.max_fps = float(max_fps)
        self.scale = max(0.1, min(1.0, float(scale)))
        self.encode_without_clients = bool(encode_without_clients)
        self._jpeg = None
        self._frame_bgr = None
        self._seq = 0
        self._lock = threading.Lock()
        self._client_lock = threading.Lock()
        self.client_count = 0
        self.encode_ms = 0.0
        self.stream_fps = 0.0
        self._stream_count = 0
        self._stream_window = time.monotonic()

    def update_frame(self, frame):
        if frame is None:
            return
        with self._lock:
            self._frame_bgr = frame.copy()
        with self._client_lock:
            has_client = self.client_count > 0
        if not has_client and not self.encode_without_clients:
            return

        if self.scale < 0.999:
            frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale,
                               interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        ok, jpeg = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        self.encode_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._jpeg = jpeg.tobytes()
            self._seq += 1

    def latest_frame_bgr(self):
        with self._lock:
            return None if self._frame_bgr is None else self._frame_bgr.copy()

    def generate(self):
        with self._client_lock:
            self.client_count += 1
        last_seq = -1
        min_interval = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        next_emit = 0.0
        try:
            while True:
                with self._lock:
                    frame = self._jpeg
                    seq = self._seq
                if frame is None:
                    time.sleep(0.05)
                    continue
                if seq == last_seq:
                    time.sleep(0.005)
                    continue
                now = time.monotonic()
                if min_interval > 0 and now < next_emit:
                    time.sleep(min(0.01, next_emit - now))
                    continue
                last_seq = seq
                if min_interval > 0:
                    next_emit = time.monotonic() + min_interval
                self._stream_count += 1
                now = time.monotonic()
                if now - self._stream_window >= 1.0:
                    self.stream_fps = self._stream_count / (now - self._stream_window)
                    self._stream_count = 0
                    self._stream_window = now
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                       frame + b"\r\n")
        finally:
            with self._client_lock:
                self.client_count = max(0, self.client_count - 1)
