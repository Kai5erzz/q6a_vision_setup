import time
from typing import Callable, Optional

import cv2

from vision_framework.camera.camera_utils import open_camera
from vision_framework.detection.base import DetectorBase
from vision_framework.utils.fps import FpsCounter


class VisionLoop:
    def __init__(self, detector: DetectorBase,
                 on_result: Optional[Callable] = None,
                 on_frame: Optional[Callable] = None,
                 on_camera_open: Optional[Callable] = None,
                 camera_device: Optional[str] = None,
                 camera_width: int = 1280,
                 camera_height: int = 720,
                 camera_fps: int = 60,
                 camera_fourcc: str = "MJPG",
                 camera_backend: str = "gstreamer",
                 gst_decoder: str = "nvv4l2decoder",
                 headless: bool = True,
                 replay_dir: str = None):
        self.detector = detector
        self.on_result = on_result
        self.on_frame = on_frame
        self.on_camera_open = on_camera_open
        self.camera_device = camera_device
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.camera_fourcc = camera_fourcc
        self.camera_backend = camera_backend
        self.gst_decoder = gst_decoder
        self.headless = headless
        self.replay_dir = replay_dir
        self.running = False
        self.fps_counter = FpsCounter()

    def run(self):
        cap, dev, name, w, h, fps = open_camera(
            device=self.camera_device,
            fourcc=self.camera_fourcc,
            width=self.camera_width,
            height=self.camera_height,
            fps=self.camera_fps,
            backend=self.camera_backend,
            gst_decoder=self.gst_decoder,
            replay_dir=self.replay_dir,
        )
        if cap is None:
            return

        print(f"[VISION] camera={dev} {name} {w}x{h}@{fps:.1f}")
        print(f"[VISION] detector={self.detector.name}")
        if self.on_camera_open:
            self.on_camera_open(dev, name, w, h, fps)
        self.running = True
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.001)
                    continue
                result = self.detector.detect(frame)
                fps_now = self.fps_counter.tick()
                if self.on_result:
                    self.on_result(frame, result, fps_now)
                if self.on_frame:
                    self.on_frame(frame, result, fps_now)
                if not self.headless:
                    cv2.imshow("Jetson Vision", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            print("\n[VISION] interrupted")
        finally:
            self.running = False
            cap.release()
            self.detector.close()
            if not self.headless:
                cv2.destroyAllWindows()
            print("[VISION] stopped")

    def stop(self):
        self.running = False
