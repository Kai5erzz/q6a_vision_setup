import time
from collections import deque


class FpsCounter:
    def __init__(self, window: int = 30):
        self._times = deque(maxlen=window)
        self.fps = 0.0

    def tick(self) -> float:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) >= 2:
            dt = self._times[-1] - self._times[0]
            self.fps = (len(self._times) - 1) / dt if dt > 0 else 0.0
        return self.fps
