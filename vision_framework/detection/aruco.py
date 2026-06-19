"""
ArUco 标记检测器。

从 vision_app/detectors.py 整理而来，适配 DetectorBase 接口。
"""

import cv2
import numpy as np
from typing import Optional

from vision_framework.detection.base import DetectorBase, DetectionResult


class ArucoDetector(DetectorBase):
    """ArUco 标记检测器。"""
    name = "aruco"

    def __init__(self, dict_name="DICT_4X4_50", **kwargs):
        self.dict_name = dict_name
        try:
            aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
            params = cv2.aruco.DetectorParameters()
            self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        except Exception as e:
            print(f"[WARNING] ArUco 初始化失败: {e}")
            self._detector = None

    def detect(self, frame, timestamp=None) -> DetectionResult:
        if self._detector is None:
            return DetectionResult(ok=False)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        corners, ids, _ = self._detector.detectMarkers(gray)

        if ids is None or len(ids) == 0:
            return DetectionResult(ok=False)

        # 取第一个标记
        c = corners[0].reshape(-1, 2)
        cx = float(np.mean(c[:, 0]))
        cy = float(np.mean(c[:, 1]))
        x1, y1 = int(np.min(c[:, 0])), int(np.min(c[:, 1]))
        x2, y2 = int(np.max(c[:, 0])), int(np.max(c[:, 1]))

        return DetectionResult(
            ok=True,
            target_x=cx,
            target_y=cy,
            confidence=1.0,
            bbox=(x1, y1, x2, y2),
            extra={'tag_id': int(ids[0][0])},
        )
