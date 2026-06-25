from .base import DetectionResult, DetectorBase
from .e2025_raw import E2025Detector as RawE2025Detector


class E2025TargetDetector(DetectorBase):
    name = "e2025_target"

    def __init__(self, target_only=True, fast_mode=False, **kwargs):
        self.raw = RawE2025Detector(
            target_only=target_only,
            fast_mode=fast_mode,
            **kwargs,
        )

    def detect(self, frame, timestamp=None) -> DetectionResult:
        raw = self.raw.detect(frame)
        h, w = frame.shape[:2]
        target = raw.get("target_center")
        status = raw.get("status", "LOST")
        ok = bool(target) and status not in ("LOST", "")
        if target:
            cx, cy = float(target[0]), float(target[1])
        else:
            cx, cy = w / 2.0, h / 2.0

        black_frame = raw.get("black_frame") or {}
        bbox = black_frame.get("bbox")
        if bbox and len(bbox) == 4:
            bbox = tuple(int(v) for v in bbox)
        else:
            bbox = None

        frame_conf = float(raw.get("frame_confidence", 0.0) or 0.0)
        rings_conf = float(raw.get("rings_confidence", 0.0) or 0.0)
        confidence = max(frame_conf, rings_conf)
        return DetectionResult(
            ok=ok,
            target_x=round(cx, 1),
            target_y=round(cy, 1),
            confidence=round(confidence, 3),
            bbox=bbox,
            infer_ms=float(raw.get("detect_ms", 0.0) or 0.0),
            extra={
                "class_name": "e2025_target",
                "status": status,
                "center_source": raw.get("center_source", ""),
                "frame_confidence": frame_conf,
                "rings_confidence": rings_conf,
                "ring_state": raw.get("ring_state", ""),
                "raw": raw,
            },
        )
