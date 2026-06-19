"""
YOLO 目标检测器。

从 vision_app/detectors.py 整理而来，适配 DetectorBase 接口。
需要安装 ultralytics: pip install ultralytics
"""

import os
import cv2
import numpy as np
from typing import Optional

from vision_framework.detection.base import DetectorBase, DetectionResult


class YoloDetector(DetectorBase):
    """YOLO 目标检测器（CPU 推理）。

    选择最大的检测结果作为主目标。

    Args:
        model_path:    模型文件路径
        imgsz:         推理尺寸
        conf:          置信度阈值
        iou:           NMS IoU 阈值
        classes:       过滤类别列表
        max_det:       最大检测数
        target_select: 目标选择策略 ("largest" 或 "center")
    """
    name = "yolo"

    def __init__(self, model_path=None, imgsz=320, conf=0.35, iou=0.45,
                 classes=None, max_det=10, target_select="largest",
                 download_model=True, **kwargs):
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.classes = classes
        self.max_det = max_det
        self.target_select = target_select
        self._model = None
        self._class_names = {}
        self.error = None

        if model_path is None:
            model_path = os.path.expanduser("~/q6a_vision_setup/models/yolov8n.pt")
        self.model_path = model_path

        try:
            from ultralytics import YOLO
            if not os.path.isfile(model_path):
                if download_model:
                    print(f"[YOLO] 模型未找到: {model_path}, 下载 yolov8n.pt...")
                    os.makedirs(os.path.dirname(model_path), exist_ok=True)
                    self._model = YOLO("yolov8n.pt")
                    import shutil
                    default_cache = os.path.expanduser("~/.cache/ultralytics/yolov8n.pt")
                    for candidate in ["yolov8n.pt", default_cache]:
                        if os.path.isfile(candidate):
                            shutil.copy2(candidate, model_path)
                            print(f"[YOLO] 模型已保存到 {model_path}")
                            break
                else:
                    self.error = f"模型未找到: {model_path}"
                    return

            if self._model is None:
                self._model = YOLO(model_path)

            self._class_names = self._model.names if hasattr(self._model, 'names') else {}
            print(f"[YOLO] 已加载模型: {model_path} ({len(self._class_names)} 个类别)")
        except ImportError:
            self.error = "ultralytics 未安装 (pip install ultralytics)"
        except Exception as e:
            self.error = f"YOLO 加载失败: {e}"

    def detect(self, frame, timestamp=None) -> DetectionResult:
        if self._model is None:
            return DetectionResult(ok=False, extra={'error': self.error or 'model not loaded'})

        h, w = frame.shape[:2]
        try:
            results = self._model(frame, imgsz=self.imgsz, conf=self.conf,
                                   iou=self.iou, max_det=self.max_det,
                                   classes=self.classes, verbose=False)
        except Exception as e:
            return DetectionResult(ok=False, extra={'error': str(e)})

        if not results or len(results) == 0:
            return DetectionResult(ok=False)

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return DetectionResult(ok=False)

        detections = []
        boxes = result.boxes
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            conf_val = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            cls_name = self._class_names.get(cls_id, f"class_{cls_id}")
            bw, bh = x2 - x1, y2 - y1
            cx = x1 + bw / 2.0
            cy = y1 + bh / 2.0
            detections.append({
                'cx': cx, 'cy': cy,
                'confidence': round(conf_val, 3),
                'bbox': (x1, y1, x2, y2),
                'class_id': cls_id,
                'class_name': cls_name,
                'area': bw * bh,
            })

        if not detections:
            return DetectionResult(ok=False)

        if self.target_select == "center":
            center_x, center_y = w / 2.0, h / 2.0
            detections.sort(key=lambda d: (d['cx'] - center_x)**2 + (d['cy'] - center_y)**2)
        else:
            detections.sort(key=lambda d: d['area'], reverse=True)

        primary = detections[0]
        return DetectionResult(
            ok=True,
            target_x=primary['cx'],
            target_y=primary['cy'],
            confidence=primary['confidence'],
            bbox=primary['bbox'],
            extra={
                'class_id': primary['class_id'],
                'class_name': primary['class_name'],
                'all_detections': detections,
            })


class YoloPersonDetector(YoloDetector):
    """YOLO 人体检测器（仅检测 COCO class 0: person）。"""
    name = "yolo_person"

    def __init__(self, **kwargs):
        kwargs['classes'] = [0]
        super().__init__(**kwargs)
