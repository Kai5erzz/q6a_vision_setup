"""
通用视觉运行循环。

将摄像头采集、检测器、回调/发送/Web预览串联为一个标准流程。

用法：
    from vision_framework.runtime.vision_loop import VisionLoop

    loop = VisionLoop(
        detector=my_detector,
        on_result=my_callback,
        camera_device="/dev/video2",
        camera_width=640,
        camera_height=480,
    )
    loop.run()
"""

import time
import cv2
import threading
from typing import Callable, Optional, Any

from vision_framework.detection.base import DetectorBase, DetectionResult
from vision_framework.utils.fps import FpsCounter


class VisionLoop:
    """通用视觉运行循环。

    流程：摄像头采集 → 检测器处理 → 回调/发送/Web预览

    Args:
        detector:       检测器实例（继承 DetectorBase）
        on_result:      检测结果回调函数 (frame, result, fps) -> None
        camera_device:  摄像头设备路径（None 则自动检测）
        camera_width:   摄像头宽度
        camera_height:  摄像头高度
        camera_fps:     摄像头帧率
        camera_fourcc:  摄像头像素格式
        headless:       是否无头模式（不显示窗口）
    """

    def __init__(self,
                 detector: DetectorBase,
                 on_result: Optional[Callable] = None,
                 camera_device: Optional[str] = None,
                 camera_width: int = 640,
                 camera_height: int = 480,
                 camera_fps: int = 30,
                 camera_fourcc: str = "MJPG",
                 headless: bool = True,
                 **kwargs):
        self.detector = detector
        self.on_result = on_result
        self.camera_device = camera_device
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.camera_fourcc = camera_fourcc
        self.headless = headless
        self._running = False
        self._fps = FpsCounter()
        self._frame = None
        self._result = None
        self._lock = threading.Lock()

    def run(self):
        """运行视觉循环（阻塞）。"""
        from vision_framework.camera.camera_utils import open_camera

        cap, dev, name, w, h, fps = open_camera(
            device=self.camera_device,
            fourcc=self.camera_fourcc,
            width=self.camera_width,
            height=self.camera_height,
            fps=self.camera_fps)

        if cap is None:
            print("[ERROR] 无法打开摄像头")
            return

        print(f"[VISION] 开始运行: {dev} ({name}) {w}x{h} {fps:.0f}fps")
        print(f"[VISION] 检测器: {self.detector.name}")
        self._running = True

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.001)
                    continue

                result = self.detector.detect(frame)
                self._fps.tick()

                with self._lock:
                    self._frame = frame
                    self._result = result

                if self.on_result:
                    self.on_result(frame, result, self._fps.fps)

                if not self.headless:
                    cv2.imshow("Vision", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        except KeyboardInterrupt:
            print("\n[VISION] 用户中断")
        finally:
            self._running = False
            cap.release()
            if not self.headless:
                cv2.destroyAllWindows()
            print("[VISION] 已停止")

    def stop(self):
        """停止运行循环。"""
        self._running = False

    @property
    def fps(self) -> float:
        return self._fps.fps

    @property
    def current_frame(self):
        with self._lock:
            return self._frame

    @property
    def current_result(self):
        with self._lock:
            return self._result
