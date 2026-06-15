#!/usr/bin/env python3
"""
NPU YOLO Detector for Q6A Vision Setup.

Uses qai_appbuilder 2.38.0 + QAIRT SDK for NPU inference.
Based on official yolov8_det demo from ai-engine-direct-helper.

Usage:
    source ~/q6a_vision_setup/npu/venv_qai238/bin/activate
    source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh
    python3 -c "from npu_yolo_detector import YoloNpuDetector; ..."
"""

import os
import sys
import time
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from PIL.Image import fromarray as ImageFromArray
from torchvision.ops import nms

from qai_appbuilder import (
    QNNContext, Runtime, LogLevel, ProfilingLevel, PerfProfile, QNNConfig
)

# ---------------------------------------------------------------------------
# COCO class map (80 classes)
# ---------------------------------------------------------------------------

COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
    34: "baseball bat", 35: "baseball glove", 36: "skateboard", 37: "surfboard",
    38: "tennis racket", 39: "bottle", 40: "wine glass", 41: "cup", 42: "fork",
    43: "knife", 44: "spoon", 45: "bowl", 46: "banana", 47: "apple",
    48: "sandwich", 49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog",
    53: "pizza", 54: "donut", 55: "cake", 56: "chair", 57: "couch",
    58: "potted plant", 59: "bed", 60: "dining table", 61: "toilet", 62: "tv",
    63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone",
    68: "microwave", 69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator",
    73: "book", 74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear",
    78: "hair drier", 79: "toothbrush",
}

IMAGE_SIZE = 640

# ---------------------------------------------------------------------------
# YoloV8 QNNContext subclass (same as official demo)
# ---------------------------------------------------------------------------

class _YoloV8(QNNContext):
    def Inference(self, input_data):
        input_datas = [input_data]
        output_data = super().Inference(input_datas)
        return output_data


# ---------------------------------------------------------------------------
# Preprocessing / Postprocessing (from official demo)
# ---------------------------------------------------------------------------

def _preprocess(frame_bgr: np.ndarray, imgsz: int = 640) -> np.ndarray:
    """Convert OpenCV BGR frame to model input (NHWC float32 [0,1])."""
    # BGR -> RGB -> PIL
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb).resize((imgsz, imgsz))
    # PIL -> torch tensor -> float [0,1]
    transform = transforms.Compose([transforms.PILToTensor()])
    tensor = transform(pil_img).float().unsqueeze(0) / 255.0  # [1,C,H,W]
    # -> NHWC
    tensor = tensor.permute(0, 2, 3, 1)  # [1,H,W,C]
    return tensor.numpy()


def _batched_nms(iou_threshold, score_threshold, boxes, scores, *gather_args):
    """NMS over batches (from official demo)."""
    scores_out = []
    boxes_out = []
    args_out = [[] for _ in gather_args] if gather_args else []

    for batch_idx in range(boxes.shape[0]):
        batch_scores = scores[batch_idx]
        scores_idx = torch.nonzero(batch_scores >= score_threshold).squeeze(-1)
        batch_scores = batch_scores[scores_idx]
        batch_boxes = boxes[batch_idx, scores_idx]
        batch_args = [arg[batch_idx, scores_idx] for arg in gather_args] if gather_args else []

        if len(batch_scores) > 0:
            nms_indices = nms(batch_boxes[..., :4], batch_scores, iou_threshold)
            batch_boxes = batch_boxes[nms_indices]
            batch_scores = batch_scores[nms_indices]
            batch_args = [arg[nms_indices] for arg in batch_args]

        boxes_out.append(batch_boxes)
        scores_out.append(batch_scores)
        for i, arg in enumerate(batch_args):
            args_out[i].append(arg)

    return boxes_out, scores_out, *args_out


def _postprocess(model_output, orig_h, orig_w, score_thr=0.45, iou_thr=0.7):
    """Post-process model output to detection list.

    Returns list of dicts: [{cx, cy, bbox, confidence, class_id, class_name}, ...]
    All coordinates in original image space.
    """
    pred_boxes = torch.tensor(model_output[2].reshape(1, -1, 4))   # [1, N, 4] xyxy in 640 space
    pred_scores = torch.tensor(model_output[0].reshape(1, -1))     # [1, N]
    pred_class_idx = torch.tensor(model_output[1].reshape(1, -1))  # [1, N]

    pred_boxes, pred_scores, pred_class_idx = _batched_nms(
        iou_thr, score_thr, pred_boxes, pred_scores, pred_class_idx
    )

    scale_x = orig_w / IMAGE_SIZE
    scale_y = orig_h / IMAGE_SIZE

    detections = []
    for box, score, cls_idx in zip(pred_boxes[0], pred_scores[0], pred_class_idx[0]):
        x1 = int(box[0].item() * scale_x)
        y1 = int(box[1].item() * scale_y)
        x2 = int(box[2].item() * scale_x)
        y2 = int(box[3].item() * scale_y)
        cid = int(cls_idx.item())
        conf = score.item()
        detections.append({
            'cx': (x1 + x2) / 2.0,
            'cy': (y1 + y2) / 2.0,
            'bbox': [x1, y1, x2, y2],
            'confidence': round(conf, 3),
            'class_id': cid,
            'class_name': COCO_CLASSES.get(cid, f"class_{cid}"),
        })

    return detections


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class YoloNpuDetector:
    """NPU-accelerated YOLOv8 detector using qai_appbuilder.

    Args:
        model_name: Model name (default "yolov8")
        model_path: Path to .bin model file. If None, uses default from demo.
        imgsz: Inference image size (default 640)
        conf: NMS score threshold (default 0.45)
        iou: NMS IoU threshold (default 0.7)
        person_only: If True, only keep class_id=0 (person)
        target_select: "largest" or "center"
    """

    def __init__(self, model_name="yolov8", model_path=None, imgsz=640,
                 conf=0.45, iou=0.7, person_only=False, target_select="largest"):
        self.name = "yolo_npu_person" if person_only else "yolo_npu"
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.person_only = person_only
        self.target_select = target_select
        self.npu = True
        self.error = None

        # Locate model
        if model_path is None:
            demo_dir = os.path.expanduser(
                "~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python/yolov8_det"
            )
            model_path = os.path.join(demo_dir, "models", "yolov8_det.bin")

        if not os.path.isfile(model_path):
            self.error = f"Model not found: {model_path}"
            print(f"[ERROR] {self.error}")
            return

        # Locate QNN lib dir
        qnn_sdk_root = os.environ.get("QNN_SDK_ROOT", "")
        if not qnn_sdk_root:
            self.error = "QNN_SDK_ROOT not set. Source q6a_qai238_env.sh first."
            print(f"[ERROR] {self.error}")
            return

        qnn_dir = os.path.join(qnn_sdk_root, "lib/aarch64-oe-linux-gcc11.2")
        if not os.path.isdir(qnn_dir):
            # Fallback: search
            for candidate in ["aarch64-oe-linux-gcc9.3", "aarch64-oe-linux-gcc8.2"]:
                alt = os.path.join(qnn_sdk_root, "lib", candidate)
                if os.path.isdir(alt):
                    qnn_dir = alt
                    break

        try:
            QNNConfig.Config(qnn_dir, Runtime.HTP, LogLevel.WARN, ProfilingLevel.BASIC)
            self._model = _YoloV8(model_name, model_path)
            print(f"[NPU YOLO] Model loaded: {model_path}")
            print(f"[NPU YOLO] QNN dir: {qnn_dir}")
        except Exception as e:
            self.error = f"Model init failed: {e}"
            print(f"[ERROR] {self.error}")
            self._model = None

    def detect(self, frame_bgr):
        """Run detection on a BGR frame.

        Returns:
            dict with keys: cx, cy, err_x, err_y, confidence, status,
                            bbox, class_id, class_name, detections, infer_ms, npu
        """
        if self._model is None or self.error:
            return self._empty_result(frame_bgr)

        h, w = frame_bgr.shape[:2]

        # Preprocess
        input_data = _preprocess(frame_bgr, self.imgsz)

        # Inference
        PerfProfile.SetPerfProfileGlobal(PerfProfile.BURST)
        t0 = time.monotonic()
        try:
            model_output = self._model.Inference([input_data])
        except Exception as e:
            print(f"[NPU YOLO] Inference error: {e}")
            PerfProfile.RelPerfProfileGlobal()
            return self._empty_result(frame_bgr)
        infer_ms = (time.monotonic() - t0) * 1000.0
        PerfProfile.RelPerfProfileGlobal()

        # Post-process
        detections = _postprocess(model_output, h, w, self.conf, self.iou)

        # Filter person only
        if self.person_only:
            detections = [d for d in detections if d['class_id'] == 0]

        # Select primary target
        if not detections:
            return {
                'cx': w / 2.0, 'cy': h / 2.0,
                'err_x': 0.0, 'err_y': 0.0,
                'confidence': 0.0, 'status': 'LOST',
                'bbox': [0, 0, 0, 0],
                'class_id': -1, 'class_name': '',
                'detections': [],
                'infer_ms': round(infer_ms, 1),
                'npu': True,
            }

        if self.target_select == "center":
            center_x, center_y = w / 2.0, h / 2.0
            detections.sort(key=lambda d: (d['cx'] - center_x)**2 + (d['cy'] - center_y)**2)
        else:
            detections.sort(key=lambda d: (d['bbox'][2]-d['bbox'][0]) * (d['bbox'][3]-d['bbox'][1]), reverse=True)

        primary = detections[0]
        return {
            'cx': primary['cx'],
            'cy': primary['cy'],
            'err_x': primary['cx'] - w / 2.0,
            'err_y': primary['cy'] - h / 2.0,
            'confidence': primary['confidence'],
            'status': 'OK',
            'bbox': primary['bbox'],
            'class_id': primary['class_id'],
            'class_name': primary['class_name'],
            'detections': detections,
            'infer_ms': round(infer_ms, 1),
            'npu': True,
        }

    def _empty_result(self, frame_bgr):
        h, w = frame_bgr.shape[:2] if frame_bgr is not None else (720, 1280)
        return {
            'cx': w / 2.0, 'cy': h / 2.0,
            'err_x': 0.0, 'err_y': 0.0,
            'confidence': 0.0, 'status': 'LOST',
            'bbox': [0, 0, 0, 0],
            'class_id': -1, 'class_name': '',
            'detections': [],
            'infer_ms': 0.0,
            'npu': True,
        }

    def close(self):
        if hasattr(self, '_model') and self._model is not None:
            del self._model
            self._model = None
