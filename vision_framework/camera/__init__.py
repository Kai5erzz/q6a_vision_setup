"""摄像头采集模块。"""

from vision_framework.camera.camera_utils import auto_detect_camera, open_camera
from vision_framework.camera.highspeed_camera import (
    scan_devices, find_camera_profiles, find_best_mode,
)
