"""Per-frame phase latency tracker (glass-to-glass).

Captures monotonic timestamps at each processing stage:
  t_capture → t_preprocess → t_infer → t_postprocess → t_serial

Provides:
  - Per-frame LatencyRecord with all stage timestamps + deltas
  - Windowed percentile stats (P50/P99) over a sliding window
  - CSV logging for offline analysis
  - JSON-serializable snapshot for dashboard/API
"""

import csv
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LatencyRecord:
    """Timestamps for a single frame's journey through the pipeline."""
    frame_idx: int = 0
    t_capture: float = 0.0       # frame read from camera complete
    t_preprocess: float = 0.0    # letterbox / resize / normalize done
    t_infer: float = 0.0         # TensorRT execution complete
    t_postprocess: float = 0.0   # NMS / decoding complete
    t_serial: float = 0.0        # serial bytes sent
    t_overlay: float = 0.0       # overlay drawn (if applicable)

    @property
    def glass_to_glass(self) -> float:
        """End-to-end latency: capture to serial (or postprocess if no serial)."""
        end = self.t_serial if self.t_serial > 0 else self.t_postprocess
        if self.t_capture <= 0 or end <= 0:
            return 0.0
        return (end - self.t_capture) * 1000.0  # ms

    @property
    def capture_to_infer(self) -> float:
        if self.t_capture <= 0 or self.t_infer <= 0:
            return 0.0
        return (self.t_infer - self.t_capture) * 1000.0

    @property
    def preprocess_ms(self) -> float:
        if self.t_capture <= 0 or self.t_preprocess <= 0:
            return 0.0
        return (self.t_preprocess - self.t_capture) * 1000.0

    @property
    def infer_ms(self) -> float:
        if self.t_preprocess <= 0 or self.t_infer <= 0:
            return 0.0
        return (self.t_infer - self.t_preprocess) * 1000.0

    @property
    def postprocess_ms(self) -> float:
        if self.t_infer <= 0 or self.t_postprocess <= 0:
            return 0.0
        return (self.t_postprocess - self.t_infer) * 1000.0

    @property
    def serial_ms(self) -> float:
        if self.t_postprocess <= 0 or self.t_serial <= 0:
            return 0.0
        return (self.t_serial - self.t_postprocess) * 1000.0

    def to_dict(self) -> dict:
        return {
            "frame_idx": self.frame_idx,
            "glass_to_glass_ms": round(self.glass_to_glass, 2),
            "preprocess_ms": round(self.preprocess_ms, 2),
            "infer_ms": round(self.infer_ms, 2),
            "postprocess_ms": round(self.postprocess_ms, 2),
            "serial_ms": round(self.serial_ms, 2),
            "capture_to_infer_ms": round(self.capture_to_infer, 2),
        }


class LatencyTracker:
    """Sliding-window latency statistics tracker.

    Thread-safe: records are added from worker threads, stats read from
    dashboard/API thread.
    """

    def __init__(self, window_size: int = 200, csv_path: Optional[str] = None):
        self._window_size = max(20, window_size)
        self._lock = threading.Lock()
        self._records: deque = deque(maxlen=self._window_size)
        self._total_records = 0
        self._csv_path = csv_path
        self._csv_file = None
        self._csv_writer = None

        if csv_path:
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            self._csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow([
                "frame_idx", "t_capture", "t_preprocess", "t_infer",
                "t_postprocess", "t_serial", "glass_to_glass_ms",
                "preprocess_ms", "infer_ms", "postprocess_ms", "serial_ms",
            ])
            self._csv_file.flush()

    def record(self, rec: LatencyRecord):
        """Add a completed latency record."""
        with self._lock:
            self._records.append(rec)
            self._total_records += 1
            if self._csv_writer:
                self._csv_writer.writerow([
                    rec.frame_idx,
                    f"{rec.t_capture:.6f}", f"{rec.t_preprocess:.6f}",
                    f"{rec.t_infer:.6f}", f"{rec.t_postprocess:.6f}",
                    f"{rec.t_serial:.6f}",
                    f"{rec.glass_to_glass:.2f}", f"{rec.preprocess_ms:.2f}",
                    f"{rec.infer_ms:.2f}", f"{rec.postprocess_ms:.2f}",
                    f"{rec.serial_ms:.2f}",
                ])
                if self._total_records % 50 == 0:
                    self._csv_file.flush()

    def new_record(self, frame_idx: int = 0) -> LatencyRecord:
        """Create a new LatencyRecord with capture timestamp set to now."""
        return LatencyRecord(frame_idx=frame_idx, t_capture=time.perf_counter())

    def stats(self) -> dict:
        """Compute windowed percentile statistics."""
        with self._lock:
            records = list(self._records)
        if not records:
            return {"count": 0}

        g2g = sorted(r.glass_to_glass for r in records if r.glass_to_glass > 0)
        pre = sorted(r.preprocess_ms for r in records if r.preprocess_ms > 0)
        inf = sorted(r.infer_ms for r in records if r.infer_ms > 0)
        post = sorted(r.postprocess_ms for r in records if r.postprocess_ms > 0)
        ser = sorted(r.serial_ms for r in records if r.serial_ms > 0)

        def percentiles(arr):
            if not arr:
                return {"p50": 0, "p99": 0, "min": 0, "max": 0, "mean": 0}
            n = len(arr)
            return {
                "p50": round(arr[int(n * 0.50)], 2),
                "p99": round(arr[min(int(n * 0.99), n - 1)], 2),
                "min": round(arr[0], 2),
                "max": round(arr[-1], 2),
                "mean": round(sum(arr) / n, 2),
            }

        return {
            "count": len(records),
            "total_records": self._total_records,
            "glass_to_glass": percentiles(g2g),
            "preprocess": percentiles(pre),
            "infer": percentiles(inf),
            "postprocess": percentiles(post),
            "serial": percentiles(ser),
        }

    def latest(self) -> Optional[dict]:
        """Get the most recent record as dict."""
        with self._lock:
            if not self._records:
                return None
            return self._records[-1].to_dict()

    def close(self):
        if self._csv_file:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    def __del__(self):
        self.close()
