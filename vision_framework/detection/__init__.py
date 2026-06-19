"""检测器接口与内置检测器。"""

from vision_framework.detection.base import DetectorBase, DetectionResult
from vision_framework.detection.factory import create_detector, register_detector
