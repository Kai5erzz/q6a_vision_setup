from .base import DetectionResult, DetectorBase
from .e2025 import E2025TargetDetector
from .yellow_block import YellowBlockDetector

try:
    from .yolo_trt import TrtYoloDetector
except Exception:
    TrtYoloDetector = None

__all__ = [
    "DetectionResult",
    "DetectorBase",
    "E2025TargetDetector",
    "TrtYoloDetector",
    "YellowBlockDetector",
]
