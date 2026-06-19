"""
自定义检测器模板。

用户修改此文件来实现自己的检测逻辑。
"""

import cv2
import numpy as np
from vision_framework.detection.base import DetectorBase, DetectionResult


class MyDetector(DetectorBase):
    """
    自定义检测器。

    修改 detect() 方法来实现你的检测逻辑。

    输入:
        frame: OpenCV BGR 图像 (numpy array)
        timestamp: 可选时间戳

    输出:
        DetectionResult 对象
    """

    name = "my_detector"

    def __init__(self, **kwargs):
        # 初始化你的参数
        self.threshold = kwargs.get('threshold', 128)

    def detect(self, frame, timestamp=None) -> DetectionResult:
        """
        在这里实现你的检测逻辑。

        示例：检测画面中最亮的区域。
        """
        h, w = frame.shape[:2]

        # 转灰度
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 高斯模糊
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)

        # 阈值分割
        _, thresh = cv2.threshold(blurred, self.threshold, 255, cv2.THRESH_BINARY)

        # 查找轮廓
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return DetectionResult(ok=False)

        # 找最大轮廓
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < 100:
            return DetectionResult(ok=False)

        # 计算中心
        M = cv2.moments(largest)
        if M['m00'] > 0:
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
        else:
            x, y, bw, bh = cv2.boundingRect(largest)
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        x, y, bw, bh = cv2.boundingRect(largest)

        return DetectionResult(
            ok=True,
            target_x=cx,
            target_y=cy,
            confidence=min(area / (w * h * 0.1), 1.0),
            bbox=(x, y, x + bw, y + bh),
            extra={'area': area},
        )
