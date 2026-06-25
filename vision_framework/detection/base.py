from dataclasses import dataclass, field
from typing import Any, Optional, Tuple


@dataclass
class DetectionResult:
    ok: bool = False
    target_x: float = 0.0
    target_y: float = 0.0
    confidence: float = 0.0
    bbox: Optional[Tuple[int, int, int, int]] = None
    infer_ms: float = 0.0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = {
            "ok": self.ok,
            "target_x": self.target_x,
            "target_y": self.target_y,
            "confidence": self.confidence,
            "infer_ms": self.infer_ms,
        }
        if self.bbox is not None:
            data["bbox"] = list(self.bbox)
        if self.extra:
            data["extra"] = self.extra
        return data


class DetectorBase:
    name = "base"

    def detect(self, frame, timestamp: Optional[float] = None) -> DetectionResult:
        raise NotImplementedError

    def close(self) -> None:
        pass
