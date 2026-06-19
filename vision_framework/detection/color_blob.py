"""
通用 HSV 色块检测器。

从 vision_app/detectors.py 整理而来，适配 DetectorBase 接口。
"""

import cv2
import numpy as np
from typing import Optional

from vision_framework.detection.base import DetectorBase, DetectionResult


class PlaceholderDetector(DetectorBase):
    """占位检测器：始终返回画面中心（用于测试）。"""
    name = "placeholder"

    def detect(self, frame, timestamp=None) -> DetectionResult:
        h, w = frame.shape[:2]
        return DetectionResult(
            ok=True,
            target_x=w / 2.0,
            target_y=h / 2.0,
            confidence=1.0,
            bbox=(int(w/2 - 50), int(h/2 - 50), int(w/2 + 50), int(h/2 + 50)),
        )


class ColorBlobDetector(DetectorBase):
    """HSV 色块检测器。

    检测 HSV 阈值范围内最大的色块。
    红色色相跨越 0/180 边界时自动合并两个范围。

    Args:
        h_min, h_max: 色相范围 (0~180)
        s_min, s_max: 饱和度范围 (0~255)
        v_min, v_max: 明度范围 (0~255)
        min_area:     最小面积阈值
    """
    name = "color_blob"

    DEFAULT_H_MIN = 0
    DEFAULT_H_MAX = 10
    DEFAULT_S_MIN = 120
    DEFAULT_S_MAX = 255
    DEFAULT_V_MIN = 100
    DEFAULT_V_MAX = 255
    DEFAULT_MIN_AREA = 200

    def __init__(self, h_min=None, h_max=None, s_min=None, s_max=None,
                 v_min=None, v_max=None, min_area=None, **kwargs):
        self.h_min = h_min if h_min is not None else self.DEFAULT_H_MIN
        self.h_max = h_max if h_max is not None else self.DEFAULT_H_MAX
        self.s_min = s_min if s_min is not None else self.DEFAULT_S_MIN
        self.s_max = s_max if s_max is not None else self.DEFAULT_S_MAX
        self.v_min = v_min if v_min is not None else self.DEFAULT_V_MIN
        self.v_max = v_max if v_max is not None else self.DEFAULT_V_MAX
        self.min_area = min_area if min_area is not None else self.DEFAULT_MIN_AREA
        self._erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame, timestamp=None) -> DetectionResult:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]

        # 红色跨越 0/180 边界时合并两个范围
        if self.h_min <= 10 and self.h_max <= 30:
            mask1 = cv2.inRange(hsv,
                                np.array([self.h_min, self.s_min, self.v_min]),
                                np.array([self.h_max, self.s_max, self.v_max]))
            mask2 = cv2.inRange(hsv,
                                np.array([180 - self.h_max, self.s_min, self.v_min]),
                                np.array([180, self.s_max, self.v_max]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv,
                               np.array([self.h_min, self.s_min, self.v_min]),
                               np.array([self.h_max, self.s_max, self.v_max]))

        mask = cv2.erode(mask, self._erode_kernel, iterations=1)
        mask = cv2.dilate(mask, self._dilate_kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return DetectionResult(ok=False, extra={'mask': mask})

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < self.min_area:
            return DetectionResult(ok=False, extra={'mask': mask})

        x, y, bw, bh = cv2.boundingRect(largest)
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        confidence = min(area / (h * w * 0.05), 1.0)

        return DetectionResult(
            ok=True,
            target_x=cx,
            target_y=cy,
            confidence=round(confidence, 3),
            bbox=(x, y, x + bw, y + bh),
            extra={'area': area, 'mask': mask},
        )
