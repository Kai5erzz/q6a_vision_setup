"""
黄色色块检测器。

从 vision_app/detectors.py 整理而来，适配 DetectorBase 接口。
"""

import time
import cv2
import numpy as np
from typing import Optional

from vision_framework.detection.base import DetectorBase, DetectionResult


class YellowBlockDetector(DetectorBase):
    """黄色色块检测器。

    在 HSV 空间检测黄色色块，输出目标中心和误差。

    Args:
        h_min, h_max: 色相范围
        s_min:        最小饱和度
        v_min:        最小明度
        min_area:     最小面积
        max_area:     最大面积
        morph_kernel: 形态学核大小
        target_select: 目标选择策略 ("largest" 或 "center")
    """
    name = "yellow_block"

    DEFAULT_H_MIN = 22
    DEFAULT_H_MAX = 40
    DEFAULT_S_MIN = 80
    DEFAULT_V_MIN = 100
    DEFAULT_MIN_AREA = 100
    DEFAULT_MAX_AREA = 999999
    DEFAULT_MORPH_KERNEL = 5

    def __init__(self, h_min=None, h_max=None, s_min=None, v_min=None,
                 min_area=None, max_area=None, morph_kernel=None,
                 target_select="largest", **kwargs):
        self.h_min = h_min if h_min is not None else self.DEFAULT_H_MIN
        self.h_max = h_max if h_max is not None else self.DEFAULT_H_MAX
        self.s_min = s_min if s_min is not None else self.DEFAULT_S_MIN
        self.v_min = v_min if v_min is not None else self.DEFAULT_V_MIN
        self.min_area = min_area if min_area is not None else self.DEFAULT_MIN_AREA
        self.max_area = max_area if max_area is not None else self.DEFAULT_MAX_AREA
        self.morph_kernel = morph_kernel if morph_kernel is not None else self.DEFAULT_MORPH_KERNEL
        self.target_select = target_select
        self.last_mask = None
        self._update_kernels()

    def _update_kernels(self):
        k = max(3, self.morph_kernel)
        if k % 2 == 0:
            k += 1
        self._morph_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self._morph_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def detect(self, frame, timestamp=None) -> DetectionResult:
        t0 = time.monotonic()
        h, w = frame.shape[:2]

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([self.h_min, self.s_min, self.v_min], dtype=np.uint8)
        upper = np.array([self.h_max, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_close)
        self.last_mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        valid = [(c, cv2.contourArea(c)) for c in contours
                 if self.min_area <= cv2.contourArea(c) <= self.max_area]

        detect_ms = (time.monotonic() - t0) * 1000.0

        if not valid:
            return DetectionResult(
                ok=False,
                target_x=w / 2.0,
                target_y=h / 2.0,
                extra={
                    'detect_ms': round(detect_ms, 2),
                    'mask_area': int(np.sum(mask > 0)),
                    'mask': mask,
                })

        if self.target_select == "center":
            center_x, center_y = w / 2.0, h / 2.0
            valid.sort(key=lambda item:
                       (cv2.moments(item[0])['m10'] / (cv2.moments(item[0])['m00'] + 1e-6) - center_x) ** 2 +
                       (cv2.moments(item[0])['m01'] / (cv2.moments(item[0])['m00'] + 1e-6) - center_y) ** 2)
        else:
            valid.sort(key=lambda item: item[1], reverse=True)

        contour, area = valid[0]
        x, y, bw, bh = cv2.boundingRect(contour)
        M = cv2.moments(contour)
        if M['m00'] > 0:
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
        else:
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        err_x = cx - w / 2.0
        err_y = cy - h / 2.0
        confidence = min(1.0, area / (w * h * 0.25))

        return DetectionResult(
            ok=True,
            target_x=round(float(cx), 1),
            target_y=round(float(cy), 1),
            confidence=round(float(confidence), 3),
            bbox=(x, y, x + bw, y + bh),
            extra={
                'err_x': round(float(err_x), 1),
                'err_y': round(float(err_y), 1),
                'area': round(float(area), 1),
                'mask_area': int(np.sum(mask > 0)),
                'detect_ms': round(detect_ms, 2),
                'mask': mask,
            })
