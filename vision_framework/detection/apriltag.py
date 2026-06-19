"""
AprilTag 标记检测器。

从 vision_app/detectors.py 整理而来，适配 DetectorBase 接口。
"""

import cv2
import numpy as np
from typing import Optional

from vision_framework.detection.base import DetectorBase, DetectionResult


class AprilTagDetector(DetectorBase):
    """AprilTag 标记检测器。"""
    name = "apriltag"

    def __init__(self, family="tag36h11", **kwargs):
        self.family = family
        self._detector = None
        try:
            import pupil_apriltags
            self._detector = pupil_apriltags.Detector(families=family)
        except ImportError:
            try:
                import apriltag
                self._detector = apriltag.Detector(apriltag.DetectorOptions(families=family))
            except ImportError:
                print("[WARNING] 未找到 AprilTag 库 (pupil-apriltags 或 apriltag)")

    def detect(self, frame, timestamp=None) -> DetectionResult:
        if self._detector is None:
            return DetectionResult(ok=False)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        results_raw = self._detector.detect(gray)

        if not results_raw:
            return DetectionResult(ok=False)

        r = results_raw[0]
        cx = float(r.center[0])
        cy = float(r.center[1])
        c = r.corners
        x1, y1 = int(np.min(c[:, 0])), int(np.min(c[:, 1]))
        x2, y2 = int(np.max(c[:, 0])), int(np.max(c[:, 1]))
        margin = float(r.decision_margin) if hasattr(r, 'decision_margin') else 0.0

        return DetectionResult(
            ok=True,
            target_x=cx,
            target_y=cy,
            confidence=min(margin / 100.0, 1.0),
            bbox=(x1, y1, x2, y2),
            extra={'tag_id': int(r.tag_id), 'margin': margin},
        )
