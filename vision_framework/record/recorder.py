"""Frame recorder with ring buffer and async disk writer.

Design:
- submit_frame() is a non-blocking call that puts (frame, metadata) into a
  bounded deque.  If the deque is full the oldest entry is silently dropped
  and a counter is bumped.
- A background writer thread drains the deque and writes JPEG images +
  JSONL sidecar metadata to disk.
- When recording is disabled (default), submit_frame() is a one-line no-op
  check so the live path pays zero cost.
"""

import json
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import cv2


@dataclass
class FrameMeta:
    """Per-frame metadata written to the JSONL sidecar."""
    frame_idx: int
    capture_ts: float          # monotonic timestamp from capture
    record_ts: float = 0.0     # monotonic timestamp when recorder received it
    detect_result: Optional[Dict[str, Any]] = None
    serial_bytes: Optional[str] = None   # hex-encoded or None


class RecordingSession:
    """Manages a single recording session on disk.

    Directory layout:
        {session_dir}/
            meta.jsonl          # one JSON line per frame
            frames/00000000.jpg
            frames/00000001.jpg
            ...
    """

    def __init__(self, session_dir: str, jpeg_quality: int = 80):
        self.session_dir = session_dir
        self.jpeg_quality = max(10, min(95, jpeg_quality))
        self.frames_dir = os.path.join(session_dir, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)
        self.meta_path = os.path.join(session_dir, "meta.jsonl")
        self._meta_f = open(self.meta_path, "a", encoding="utf-8")
        self._written = 0

    def write_frame(self, frame, meta: FrameMeta) -> bool:
        """Write one frame image + metadata line. Returns True on success."""
        fname = f"{meta.frame_idx:08d}.jpg"
        fpath = os.path.join(self.frames_dir, fname)
        ok = cv2.imwrite(fpath, frame,
                         [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return False
        meta_dict = asdict(meta)
        self._meta_f.write(json.dumps(meta_dict, ensure_ascii=False) + "\n")
        self._meta_f.flush()
        self._written += 1
        return True

    @property
    def frames_written(self) -> int:
        return self._written

    def close(self):
        if self._meta_f:
            self._meta_f.close()
            self._meta_f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FrameRecorder:
    """Non-blocking frame recorder with bounded ring buffer.

    Usage:
        recorder = FrameRecorder(session_dir, buffer_size=500)
        recorder.start()
        ...
        recorder.submit_frame(frame, capture_ts=ts, detect_result=result)
        ...
        recorder.stop()
    """

    def __init__(self, session_dir: str, buffer_size: int = 500,
                 jpeg_quality: int = 80, max_frames: int = 0,
                 max_size_mb: float = 0.0):
        self.session_dir = session_dir
        self._buffer_size = max(10, buffer_size)
        self._jpeg_quality = jpeg_quality
        self._max_frames = max_frames        # 0 = unlimited
        self._max_size_mb = max_size_mb      # 0 = unlimited

        self._buffer: deque = deque(maxlen=self._buffer_size)
        self._dropped = 0
        self._frame_idx = 0
        self._session: Optional[RecordingSession] = None
        self._writer_thread: Optional[threading.Thread] = None
        self._running = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._total_submitted = 0

    # -- public API -----------------------------------------------------------

    def start(self):
        """Start recording. Creates session dir and spawns writer thread."""
        os.makedirs(self.session_dir, exist_ok=True)
        self._session = RecordingSession(self.session_dir, self._jpeg_quality)
        self._running = True
        self._stop_event.clear()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="recorder-writer")
        self._writer_thread.start()

    def submit_frame(self, frame, capture_ts: float = 0.0,
                     detect_result: Optional[dict] = None,
                     serial_bytes: Optional[bytes] = None):
        """Submit a frame for recording. Non-blocking.

        Args:
            frame: BGR numpy array (will be copied).
            capture_ts: monotonic timestamp from the capture stage.
            detect_result: DetectionResult as dict (best-effort, may be None).
            serial_bytes: raw bytes sent over serial (hex-encoded for JSON).
        """
        if not self._running:
            return
        now = time.monotonic()
        frame_copy = frame.copy()
        serial_hex = serial_bytes.hex() if serial_bytes else None
        meta = FrameMeta(
            frame_idx=self._frame_idx,
            capture_ts=capture_ts or now,
            record_ts=now,
            detect_result=detect_result,
            serial_bytes=serial_hex,
        )
        entry = (frame_copy, meta)
        with self._lock:
            if len(self._buffer) >= self._buffer_size:
                self._dropped += 1
            self._buffer.append(entry)
            self._frame_idx += 1
            self._total_submitted += 1

    def stop(self) -> dict:
        """Stop recording and flush remaining frames. Returns stats."""
        self._running = False
        self._stop_event.set()
        if self._writer_thread:
            self._writer_thread.join(timeout=10.0)
        # flush remaining buffer
        self._flush_all()
        if self._session:
            self._session.close()
        return self.stats

    @property
    def stats(self) -> dict:
        return {
            "total_submitted": self._total_submitted,
            "frames_written": self._session.frames_written if self._session else 0,
            "frames_dropped": self._dropped,
            "buffer_size": self._buffer_size,
            "session_dir": self.session_dir,
        }

    # -- internal -------------------------------------------------------------

    def _writer_loop(self):
        """Background thread: drain buffer, write to disk, enforce limits."""
        while not self._stop_event.is_set():
            self._drain_buffer()
            time.sleep(0.005)  # 5ms polling
        # final drain after stop signal
        self._flush_all()

    def _drain_buffer(self):
        """Write up to N frames per call to avoid holding lock too long."""
        batch = []
        with self._lock:
            while self._buffer:
                batch.append(self._buffer.popleft())
        for frame, meta in batch:
            if self._should_stop():
                return
            self._session.write_frame(frame, meta)

    def _flush_all(self):
        """Write all remaining buffered frames."""
        with self._lock:
            remaining = list(self._buffer)
            self._buffer.clear()
        for frame, meta in remaining:
            self._session.write_frame(frame, meta)

    def _should_stop(self) -> bool:
        if self._max_frames > 0 and self._session:
            if self._session.frames_written >= self._max_frames:
                return True
        if self._max_size_mb > 0:
            size = self._estimate_size_mb()
            if size >= self._max_size_mb:
                return True
        return False

    def _estimate_size_mb(self) -> float:
        total = 0
        frames_dir = os.path.join(self.session_dir, "frames")
        if os.path.isdir(frames_dir):
            for f in os.listdir(frames_dir):
                total += os.path.getsize(os.path.join(frames_dir, f))
        meta_path = os.path.join(self.session_dir, "meta.jsonl")
        if os.path.isfile(meta_path):
            total += os.path.getsize(meta_path)
        return total / (1024 * 1024)
