"""Replay source: drop-in replacement for cv2.VideoCapture.

Reads a recorded session directory and yields frames with timestamps.
Compatible with both VisionLoop and HighSpeedYoloRuntime without any
changes to their core logic.

Two timing modes:
- "asap" (default): yield frames as fast as possible (batch regression)
- "realtime": sleep between frames to reproduce original capture cadence
- loop: when reaching the end, restart from frame 0
"""

import json
import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class ReplaySource:
    """cv2.VideoCapture-compatible replay from a recorded session.

    The key contract that callers rely on:
        source = ReplaySource(session_dir)
        while source.isOpened():
            ret, frame = source.read()
            if not ret:
                break
        source.release()
    """

    def __init__(self, session_dir: str, mode: str = "asap",
                 loop: bool = False, jpeg_quality: int = 0):
        """
        Args:
            session_dir: path to a recording session (contains meta.jsonl + frames/).
            mode: "asap" for max speed, "realtime" to reproduce original cadence.
            loop: restart from frame 0 after the last frame.
            jpeg_quality: unused, kept for API symmetry with encoder.
        """
        self.session_dir = session_dir
        self.mode = mode
        self.loop = loop
        self._meta_path = os.path.join(session_dir, "meta.jsonl")
        self._frames_dir = os.path.join(session_dir, "frames")

        if not os.path.isfile(self._meta_path):
            raise FileNotFoundError(f"meta.jsonl not found: {self._meta_path}")
        if not os.path.isdir(self._frames_dir):
            raise FileNotFoundError(f"frames/ not found: {self._frames_dir}")

        self._metas = self._load_meta()
        self._total = len(self._metas)
        self._idx = 0
        self._opened = True
        self._last_read_ts = 0.0
        self._start_ts = 0.0

        # Infer resolution from first frame
        self._width = 0
        self._height = 0
        if self._total > 0:
            first_path = self._frame_path(0)
            img = cv2.imread(first_path)
            if img is not None:
                self._height, self._width = img.shape[:2]

    def _load_meta(self):
        metas = []
        with open(self._meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    metas.append(json.loads(line))
        return metas

    def _frame_path(self, idx: int) -> str:
        return os.path.join(self._frames_dir, f"{idx:08d}.jpg")

    # -- cv2.VideoCapture-compatible interface --------------------------------

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read next frame. Returns (True, frame) or (False, None) at end."""
        if not self._opened or self._idx >= self._total:
            if self.loop and self._total > 0:
                self._idx = 0
                self._start_ts = time.monotonic()
            else:
                return False, None

        # realtime pacing
        if self.mode == "realtime" and self._idx > 0:
            self._pace()

        path = self._frame_path(self._idx)
        frame = cv2.imread(path)
        if frame is None:
            self._idx += 1
            return False, None

        self._last_read_ts = time.monotonic()
        self._idx += 1
        return True, frame

    def isOpened(self) -> bool:
        return self._opened and self._total > 0

    def release(self):
        self._opened = False

    def get(self, prop_id: int) -> float:
        """Mimic cv2.VideoCapture.get() for common properties."""
        import cv2 as _cv2
        if prop_id == _cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == _cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop_id == _cv2.CAP_PROP_FRAME_COUNT:
            return float(self._total)
        if prop_id == _cv2.CAP_PROP_POS_FRAMES:
            return float(self._idx)
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        """Mimic cv2.VideoCapture.set(). Only POS_FRAMES is supported."""
        import cv2 as _cv2
        if prop_id == _cv2.CAP_PROP_POS_FRAMES:
            self._idx = int(value)
            return True
        return False

    # -- replay-specific extensions -------------------------------------------

    @property
    def current_capture_ts(self) -> float:
        """Get the original capture timestamp of the most recently read frame."""
        idx = self._idx - 1
        if 0 <= idx < self._total:
            return self._metas[idx].get("capture_ts", 0.0)
        return 0.0

    @property
    def current_meta(self) -> Optional[dict]:
        """Get full metadata of the most recently read frame."""
        idx = self._idx - 1
        if 0 <= idx < self._total:
            return self._metas[idx]
        return None

    @property
    def total_frames(self) -> int:
        return self._total

    @property
    def position(self) -> int:
        return self._idx

    @property
    def resolution(self) -> Tuple[int, int]:
        return (self._width, self._height)

    # -- internal -------------------------------------------------------------

    def _pace(self):
        """Sleep to reproduce original inter-frame timing."""
        if self._idx < 1 or self._idx >= self._total:
            return
        prev_ts = self._metas[self._idx - 1].get("capture_ts", 0.0)
        curr_ts = self._metas[self._idx].get("capture_ts", 0.0)
        if prev_ts <= 0 or curr_ts <= prev_ts:
            return
        target_dt = curr_ts - prev_ts
        elapsed = time.monotonic() - self._last_read_ts
        remaining = target_dt - elapsed
        if remaining > 0.001:
            time.sleep(remaining)
