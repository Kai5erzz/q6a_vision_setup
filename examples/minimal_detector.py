#!/usr/bin/env python3
"""
最小检测器示例。

演示如何创建一个自定义检测器并集成到框架中。

用法：
    python examples/minimal_detector.py
"""

import sys
import os
sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

import cv2
import numpy as np
from vision_framework.detection.base import DetectorBase, DetectionResult
from vision_framework.detection.factory import register_detector, create_detector


class RedCircleDetector(DetectorBase):
    """示例：检测红色圆形。"""

    name = "red_circle"

    def __init__(self, min_radius=20, **kwargs):
        self.min_radius = min_radius

    def detect(self, frame, timestamp=None) -> DetectionResult:
        """检测红色圆形。"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]

        # 红色 HSV 范围
        lower = np.array([0, 120, 100])
        upper = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv, lower, upper)
        lower2 = np.array([170, 120, 100])
        upper2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)

        # 形态学处理
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return DetectionResult(ok=False)

        # 找最大轮廓
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < 100:
            return DetectionResult(ok=False)

        # 拟合圆
        (cx, cy), radius = cv2.minEnclosingCircle(largest)

        if radius < self.min_radius:
            return DetectionResult(ok=False)

        return DetectionResult(
            ok=True,
            target_x=cx,
            target_y=cy,
            confidence=min(area / (w * h * 0.1), 1.0),
            bbox=(int(cx - radius), int(cy - radius),
                  int(cx + radius), int(cy + radius)),
            extra={'radius': radius, 'area': area},
        )


def main():
    # 注册自定义检测器
    register_detector("red_circle", RedCircleDetector)

    # 创建检测器实例
    detector = create_detector("red_circle", min_radius=15)
    print(f"检测器: {detector}")

    # 打开摄像头
    from vision_framework.camera.camera_utils import open_camera
    cap, dev, name, w, h, fps = open_camera()

    if cap is None:
        print("无法打开摄像头，使用测试图像")
        # 创建测试图像
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(test_frame, (320, 240), 50, (0, 0, 255), -1)
        result = detector.detect(test_frame)
        print(f"测试结果: {result.to_dict()}")
        return

    print(f"摄像头: {dev} ({name}) {w}x{h}")
    print("按 'q' 退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        result = detector.detect(frame)

        # 绘制结果
        vis = frame.copy()
        if result.ok:
            cv2.circle(vis, (int(result.target_x), int(result.target_y)),
                      20, (0, 0, 255), 2)
            cv2.putText(vis, f"conf={result.confidence:.2f}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Minimal Detector", vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
