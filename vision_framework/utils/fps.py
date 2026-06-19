"""
FPS 计算工具。
"""

import time


class FpsCounter:
    """滑动窗口 FPS 计数器。

    用法：
        fps = FpsCounter()
        while True:
            # ... 处理帧 ...
            fps.tick()
            print(f"FPS: {fps.fps}")
    """

    def __init__(self, window=1.0):
        """
        Args:
            window: 计算 FPS 的时间窗口（秒）
        """
        self.window = window
        self._count = 0
        self._start = time.monotonic()
        self.fps = 0.0

    def tick(self):
        """记录一帧。"""
        self._count += 1
        now = time.monotonic()
        elapsed = now - self._start
        if elapsed >= self.window:
            self.fps = round(self._count / elapsed, 1)
            self._count = 0
            self._start = now

    def reset(self):
        """重置计数器。"""
        self._count = 0
        self._start = time.monotonic()
        self.fps = 0.0
