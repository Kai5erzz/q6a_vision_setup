import time

import cv2
import numpy as np

from .base import DetectionResult, DetectorBase


class YellowBlockDetector(DetectorBase):
    name = "yellow_block"

    def __init__(self, h_min=22, h_max=40, s_min=80, v_min=100,
                 min_area=100, max_area=999999, morph_kernel=5,
                 target_select="largest", **_kwargs):
        self.h_min = h_min
        self.h_max = h_max
        self.s_min = s_min
        self.v_min = v_min
        self.min_area = min_area
        self.max_area = max_area
        self.morph_kernel = morph_kernel
        self.target_select = target_select
        self.last_mask = None
        self._update_kernels()

    def _update_kernels(self):
        k = max(3, int(self.morph_kernel))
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
        valid = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_area <= area <= self.max_area:
                valid.append((contour, area))

        infer_ms = (time.monotonic() - t0) * 1000.0
        if not valid:
            return DetectionResult(
                ok=False,
                target_x=w / 2.0,
                target_y=h / 2.0,
                infer_ms=infer_ms,
                extra={
                    "class_name": "yellow_block",
                    "mask_area": int(np.sum(mask > 0)),
                },
            )

        if self.target_select == "center":
            center_x, center_y = w / 2.0, h / 2.0
            valid.sort(key=lambda item: self._center_distance(item[0], center_x, center_y))
        else:
            valid.sort(key=lambda item: item[1], reverse=True)

        contour, area = valid[0]
        x, y, bw, bh = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        err_x = cx - w / 2.0
        err_y = cy - h / 2.0
        confidence = min(1.0, area / max(w * h * 0.25, 1))
        return DetectionResult(
            ok=True,
            target_x=round(float(cx), 1),
            target_y=round(float(cy), 1),
            confidence=round(float(confidence), 3),
            bbox=(x, y, x + bw, y + bh),
            infer_ms=infer_ms,
            extra={
                "class_name": "yellow_block",
                "err_x": round(float(err_x), 1),
                "err_y": round(float(err_y), 1),
                "area": round(float(area), 1),
                "mask_area": int(np.sum(mask > 0)),
            },
        )

    @staticmethod
    def _center_distance(contour, center_x, center_y):
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            x, y, w, h = cv2.boundingRect(contour)
            cx = x + w / 2.0
            cy = y + h / 2.0
        return (cx - center_x) ** 2 + (cy - center_y) ** 2
