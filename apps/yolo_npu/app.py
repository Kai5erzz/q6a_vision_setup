#!/usr/bin/env python3
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)

from vision_framework.detection.base import DetectionResult
from vision_framework.utils.draw import draw_detection
from vision_framework.yolo import (
    HighSpeedYoloRuntime,
    add_highspeed_yolo_args,
    config_from_args,
)


class Q6aNpuDetectorAdapter:
    """Adapt the Q6A dict-style NPU detector to the shared DetectionResult API."""

    def __init__(self, **kwargs):
        from vision_app.npu_yolo_detector import YoloNpuDetector

        self.inner = YoloNpuDetector(**kwargs)
        self.name = getattr(self.inner, "name", "yolo_npu")
        self.error = getattr(self.inner, "error", "") or ""

    def detect(self, frame, timestamp=None):
        raw = self.inner.detect(frame)
        h, w = frame.shape[:2]
        bbox = raw.get("bbox") or None
        if bbox and len(bbox) == 4:
            bbox = tuple(int(v) for v in bbox)
            if bbox == (0, 0, 0, 0):
                bbox = None

        detections = []
        for det in raw.get("detections", []) or []:
            item = dict(det)
            if "bbox" in item and item["bbox"] is not None:
                item["bbox"] = [int(v) for v in item["bbox"]]
            detections.append(item)

        ok = raw.get("status") == "OK" and bool(detections)
        return DetectionResult(
            ok=ok,
            target_x=float(raw.get("cx", w / 2.0)),
            target_y=float(raw.get("cy", h / 2.0)),
            confidence=float(raw.get("confidence", 0.0)),
            bbox=bbox,
            infer_ms=float(raw.get("infer_ms", 0.0)),
            extra={
                "err_x": float(raw.get("err_x", 0.0)),
                "err_y": float(raw.get("err_y", 0.0)),
                "status": raw.get("status", "LOST"),
                "class_id": int(raw.get("class_id", -1)),
                "class_name": raw.get("class_name", ""),
                "all_detections": detections,
                "npu": bool(raw.get("npu", True)),
            },
        )

    def close(self):
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()


def main():
    parser = argparse.ArgumentParser(description="Q6A QNN/NPU YOLO high-speed app")
    add_highspeed_yolo_args(parser, default_width=1280, default_height=720,
                            default_fps=180, default_port=8096)
    parser.add_argument("--person-only", action="store_true")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--target-select", choices=["largest", "center"],
                        default="largest")
    args = parser.parse_args()

    serial_link = None
    if args.serial_port:
        from vision_framework.comm import SerialLink
        serial_link = SerialLink(args.serial_port, int(args.baud))
        serial_link.open()
        print(f"[SERIAL] opened {args.serial_port} @ {args.baud}", flush=True)

    def detector_factory():
        return Q6aNpuDetectorAdapter(
            model_path=os.path.expanduser(args.model_path) if args.model_path else None,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            person_only=args.person_only,
            target_select=args.target_select,
        )

    runtime = HighSpeedYoloRuntime(
        detector_factory,
        config_from_args(args, title="Q6A YOLO NPU"),
        engine_name=os.path.basename(args.model_path or "yolov8_det.bin"),
        draw_fn=draw_detection,
        serial_link=serial_link,
        serial_payload="target",
    )

    if getattr(args, "record", None):
        from vision_framework.record.recorder import FrameRecorder
        runtime.recorder = FrameRecorder(args.record)
        print(f"[REC] will record to {args.record}", flush=True)
    runtime.replay_dir = getattr(args, "replay", None)
    runtime.run()


if __name__ == "__main__":
    main()
