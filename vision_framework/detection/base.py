"""
检测器基类和检测结果定义。

所有检测器都应继承 DetectorBase 并实现 detect() 方法。
检测结果统一使用 DetectionResult 数据类。

用户添加自定义检测器时，只需：
1. 继承 DetectorBase
2. 实现 detect(frame, timestamp=None) 方法
3. 返回 DetectionResult
"""

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple


@dataclass
class DetectionResult:
    """检测结果。

    推荐字段（不强制，用户可按需使用 extra 扩展）：
        ok:          是否检测到目标
        target_x:    目标中心 x（像素坐标）
        target_y:    目标中心 y（像素坐标）
        confidence:  置信度 (0.0~1.0)
        bbox:        目标框 (x1, y1, x2, y2)，可选
        extra:       用户自定义扩展信息
    """
    ok: bool = False
    target_x: float = 0.0
    target_y: float = 0.0
    confidence: float = 0.0
    bbox: Optional[Tuple[int, int, int, int]] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """转为字典（方便 JSON 序列化或日志输出）。"""
        d = {
            'ok': self.ok,
            'target_x': self.target_x,
            'target_y': self.target_y,
            'confidence': self.confidence,
        }
        if self.bbox is not None:
            d['bbox'] = list(self.bbox)
        if self.extra:
            d['extra'] = dict(self.extra)
        return d


class DetectorBase:
    """检测器基类。

    子类必须：
      - 设置 name 类属性（字符串标识）
      - 实现 detect(frame, timestamp=None) 方法

    示例：
        class MyDetector(DetectorBase):
            name = "my_detector"

            def detect(self, frame, timestamp=None):
                # ... 检测逻辑 ...
                return DetectionResult(ok=True, target_x=320, target_y=240)
    """

    name: str = "base"

    def detect(self, frame, timestamp: Optional[float] = None) -> DetectionResult:
        """检测目标。

        Args:
            frame:     OpenCV BGR 图像 (numpy array)
            timestamp: 可选时间戳（秒），不传则自动取当前时间

        Returns:
            DetectionResult 对象
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 detect() 方法")

    def __repr__(self):
        return f"<{self.__class__.__name__} name={self.name!r}>"
