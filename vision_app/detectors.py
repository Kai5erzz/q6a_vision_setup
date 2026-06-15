#!/usr/bin/env python3
"""
Shared detector classes for Q6A Vision Setup.
Used by vision_main.py, web_debug_panel.py, and other scripts.
"""

import os
import time
import cv2
import numpy as np


class PlaceholderDetector:
    """Always returns the frame center as the target (for testing)."""

    def __init__(self):
        self.name = "placeholder_center"

    def detect(self, frame):
        h, w = frame.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        return [{
            'cx': cx, 'cy': cy,
            'confidence': 1.0,
            'bbox': (int(cx - 50), int(cy - 50), int(cx + 50), int(cy + 50)),
            'status': 'OK',
        }]


class ColorBlobDetector:
    """HSV color blob detector for gimbal target tracking.

    Detects the largest contour within the HSV threshold range.
    Red hue wraps around 0/180, so two ranges are merged.
    """

    DEFAULT_H_MIN = 0
    DEFAULT_H_MAX = 10
    DEFAULT_S_MIN = 120
    DEFAULT_S_MAX = 255
    DEFAULT_V_MIN = 100
    DEFAULT_V_MAX = 255
    DEFAULT_MIN_AREA = 200

    def __init__(self, h_min=None, h_max=None, s_min=None, s_max=None,
                 v_min=None, v_max=None, min_area=None):
        self.name = "color_blob"
        self.h_min = h_min if h_min is not None else self.DEFAULT_H_MIN
        self.h_max = h_max if h_max is not None else self.DEFAULT_H_MAX
        self.s_min = s_min if s_min is not None else self.DEFAULT_S_MIN
        self.s_max = s_max if s_max is not None else self.DEFAULT_S_MAX
        self.v_min = v_min if v_min is not None else self.DEFAULT_V_MIN
        self.v_max = v_max if v_max is not None else self.DEFAULT_V_MAX
        self.min_area = min_area if min_area is not None else self.DEFAULT_MIN_AREA

        # Morphology kernels
        self._erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def get_hsv_dict(self):
        """Return current HSV parameters as dict."""
        return {
            'h_min': self.h_min, 'h_max': self.h_max,
            's_min': self.s_min, 's_max': self.s_max,
            'v_min': self.v_min, 'v_max': self.v_max,
            'min_area': self.min_area,
        }

    def update_hsv(self, **kwargs):
        """Update HSV parameters dynamically."""
        for k, v in kwargs.items():
            if hasattr(self, k) and v is not None:
                setattr(self, k, int(v))

    def reset_defaults(self):
        """Reset to default red-target HSV values."""
        self.h_min = self.DEFAULT_H_MIN
        self.h_max = self.DEFAULT_H_MAX
        self.s_min = self.DEFAULT_S_MIN
        self.s_max = self.DEFAULT_S_MAX
        self.v_min = self.DEFAULT_V_MIN
        self.v_max = self.DEFAULT_V_MAX
        self.min_area = self.DEFAULT_MIN_AREA

    def detect(self, frame):
        """Detect largest colour blob in frame.

        Args:
            frame: BGR image (numpy array)

        Returns:
            list with one detection dict, or empty list if lost.
            Detection dict also contains 'mask' for debug display.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        frame_area = h * w

        # Red wraps around 0/180: two ranges
        if self.h_min <= 10 and self.h_max <= 30:
            mask1 = cv2.inRange(hsv,
                                np.array([self.h_min, self.s_min, self.v_min]),
                                np.array([self.h_max, self.s_max, self.v_max]))
            mask2 = cv2.inRange(hsv,
                                np.array([180 - self.h_max, self.s_min, self.v_min]),
                                np.array([180, self.s_max, self.v_max]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv,
                               np.array([self.h_min, self.s_min, self.v_min]),
                               np.array([self.h_max, self.s_max, self.v_max]))

        # Morphology: erode then dilate
        mask = cv2.erode(mask, self._erode_kernel, iterations=1)
        mask = cv2.dilate(mask, self._dilate_kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return []

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < self.min_area:
            return []

        x, y, bw, bh = cv2.boundingRect(largest)
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        confidence = min(area / (frame_area * 0.05), 1.0)

        return [{
            'cx': cx, 'cy': cy,
            'confidence': round(confidence, 3),
            'bbox': (x, y, x + bw, y + bh),
            'status': 'OK',
            'mask': mask,
        }]


class YoloDetector:
    """YOLO object detector using ultralytics.

    Selects the largest detection as the primary target.
    """

    def __init__(self, model_path=None, imgsz=320, conf=0.35, iou=0.45,
                 classes=None, max_det=10, target_select="largest",
                 download_model=True, **kwargs):
        self.name = "yolo"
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
                    print(f"[YOLO] Model not found at {model_path}, downloading yolov8n.pt...")
                    os.makedirs(os.path.dirname(model_path), exist_ok=True)
                    self._model = YOLO("yolov8n.pt")
                    # Copy downloaded model to our path
                    import shutil
                    default_cache = os.path.expanduser("~/.cache/ultralytics/yolov8n.pt")
                    if os.path.isfile(model_path) is False:
                        # ultralytics downloads to current dir or cache
                        for candidate in ["yolov8n.pt", default_cache]:
                            if os.path.isfile(candidate):
                                shutil.copy2(candidate, model_path)
                                print(f"[YOLO] Model saved to {model_path}")
                                break
                else:
                    self.error = f"Model not found: {model_path}"
                    print(f"[ERROR] {self.error}")
                    return

            if self._model is None:
                self._model = YOLO(model_path)

            self._class_names = self._model.names if hasattr(self._model, 'names') else {}
            print(f"[YOLO] Loaded model: {model_path} ({len(self._class_names)} classes)")

        except ImportError:
            self.error = "ultralytics not installed (pip install ultralytics)"
            print(f"[ERROR] {self.error}")
        except Exception as e:
            self.error = f"YOLO load failed: {e}"
            print(f"[ERROR] {self.error}")

    def update_params(self, **kwargs):
        """Update runtime parameters (not model reload)."""
        for k in ['imgsz', 'conf', 'iou', 'max_det', 'target_select']:
            if k in kwargs and kwargs[k] is not None:
                setattr(self, k, kwargs[k])

    def detect(self, frame):
        if self._model is None:
            return []

        h, w = frame.shape[:2]
        frame_area = h * w

        try:
            results = self._model(frame, imgsz=self.imgsz, conf=self.conf,
                                   iou=self.iou, max_det=self.max_det,
                                   classes=self.classes, verbose=False)
        except Exception as e:
            return []

        if not results or len(results) == 0:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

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
            area = bw * bh

            detections.append({
                'cx': cx, 'cy': cy,
                'confidence': round(conf_val, 3),
                'bbox': (x1, y1, x2, y2),
                'class_id': cls_id,
                'class_name': cls_name,
                'area': area,
            })

        if not detections:
            return []

        # Select primary target
        if self.target_select == "center":
            # Closest to frame center
            center_x, center_y = w / 2.0, h / 2.0
            detections.sort(key=lambda d: (d['cx'] - center_x)**2 + (d['cy'] - center_y)**2)
        else:
            # Largest bbox area
            detections.sort(key=lambda d: d['area'], reverse=True)

        primary = detections[0]
        primary['status'] = 'OK'

        # Build full list for display (without status/area)
        all_dets = []
        for d in detections:
            all_dets.append({
                'cx': d['cx'], 'cy': d['cy'],
                'confidence': d['confidence'],
                'bbox': d['bbox'],
                'class_id': d['class_id'],
                'class_name': d['class_name'],
            })

        primary['detections'] = all_dets
        return [primary]


class YoloPersonDetector(YoloDetector):
    """YOLO detector filtered to person class (COCO class 0)."""

    def __init__(self, **kwargs):
        kwargs['classes'] = [0]  # person only
        super().__init__(**kwargs)
        self.name = "yolo_person"


class HogPersonDetector:
    """HOG-based person detector using OpenCV (fallback/testing only).

    Not recommended for production use. Low accuracy, no class info.
    """

    def __init__(self, **kwargs):
        self.name = "hog_person"
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

        rects, weights = self._hog.detectMultiScale(gray, winStride=(8, 8), padding=(4, 4), scale=1.05)

        if len(rects) == 0:
            return []

        # Pick the detection with highest weight
        best_idx = int(np.argmax(weights))
        x, y, bw, bh = rects[best_idx]
        conf = float(weights[best_idx])
        cx = x + bw / 2.0
        cy = y + bh / 2.0

        # Build all detections for display
        all_dets = []
        for i, (rx, ry, rbw, rbh) in enumerate(rects):
            all_dets.append({
                'cx': rx + rbw / 2.0, 'cy': ry + rbh / 2.0,
                'confidence': round(float(weights[i]), 3),
                'bbox': (int(rx), int(ry), int(rx + rbw), int(ry + rbh)),
                'class_id': 0,
                'class_name': 'person',
            })

        return [{
            'cx': cx, 'cy': cy,
            'confidence': round(conf, 3),
            'bbox': (int(x), int(y), int(x + bw), int(y + bh)),
            'status': 'OK',
            'class_id': 0,
            'class_name': 'person',
            'detections': all_dets,
        }]


def create_detector(name, **kwargs):
    """Factory to create detector by name.

    Args:
        name: 'placeholder', 'color', 'yellow', 'yellow_block', 'aruco', 'apriltag',
              'yolo', 'yolo_person', 'hog_person'
        **kwargs: passed to detector constructor

    Returns:
        detector instance
    """
    if name == "placeholder":
        return PlaceholderDetector()
    elif name == "color":
        return ColorBlobDetector(**kwargs)
    elif name in ("yellow", "yellow_block"):
        return YellowBlockDetector(**kwargs)
    elif name == "aruco":
        return ArucoDetector(**kwargs)
    elif name == "apriltag":
        return AprilTagDetector(**kwargs)
    elif name == "yolo":
        return YoloDetector(**kwargs)
    elif name == "yolo_person":
        return YoloPersonDetector(**kwargs)
    elif name == "hog_person":
        return HogPersonDetector(**kwargs)
    else:
        raise ValueError(f"Unknown detector: {name}")


class YellowBlockDetector:
    """Yellow block detector for gimbal target tracking and vision chain validation.

    Detects yellow color blocks in HSV space, outputs unified target dict
    with bbox, center, area, confidence, err_x, err_y for downstream gimbal control.
    """

    DEFAULT_H_MIN = 18
    DEFAULT_H_MAX = 45
    DEFAULT_S_MIN = 60
    DEFAULT_V_MIN = 80
    DEFAULT_MIN_AREA = 100
    DEFAULT_MAX_AREA = 999999
    DEFAULT_MORPH_KERNEL = 5

    def __init__(self, h_min=None, h_max=None, s_min=None, v_min=None,
                 min_area=None, max_area=None, morph_kernel=None,
                 target_select="largest", **kwargs):
        self.name = "yellow_block"
        self.h_min = h_min if h_min is not None else self.DEFAULT_H_MIN
        self.h_max = h_max if h_max is not None else self.DEFAULT_H_MAX
        self.s_min = s_min if s_min is not None else self.DEFAULT_S_MIN
        self.v_min = v_min if v_min is not None else self.DEFAULT_V_MIN
        self.min_area = min_area if min_area is not None else self.DEFAULT_MIN_AREA
        self.max_area = max_area if max_area is not None else self.DEFAULT_MAX_AREA
        self.morph_kernel = morph_kernel if morph_kernel is not None else self.DEFAULT_MORPH_KERNEL
        self.target_select = target_select
        self.last_mask = None
        self._update_kernels()

    def _update_kernels(self):
        k = max(3, self.morph_kernel)
        if k % 2 == 0:
            k += 1
        self._morph_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self._morph_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def get_hsv_dict(self):
        """Return current parameters as dict."""
        return {
            'h_min': self.h_min, 'h_max': self.h_max,
            's_min': self.s_min, 'v_min': self.v_min,
            'min_area': self.min_area, 'max_area': self.max_area,
            'morph_kernel': self.morph_kernel,
            'target_select': self.target_select,
        }

    def update_hsv(self, **kwargs):
        """Update parameters dynamically."""
        for k, v in kwargs.items():
            if hasattr(self, k) and v is not None:
                setattr(self, k, int(v) if k != 'target_select' else v)
        self._update_kernels()

    def reset_defaults(self):
        """Reset to default yellow HSV values."""
        self.h_min = self.DEFAULT_H_MIN
        self.h_max = self.DEFAULT_H_MAX
        self.s_min = self.DEFAULT_S_MIN
        self.v_min = self.DEFAULT_V_MIN
        self.min_area = self.DEFAULT_MIN_AREA
        self.max_area = self.DEFAULT_MAX_AREA
        self.morph_kernel = self.DEFAULT_MORPH_KERNEL
        self.target_select = "largest"
        self._update_kernels()

    def get_mask(self):
        """Return the last computed mask (or None)."""
        return self.last_mask

    def detect(self, frame):
        """Detect yellow block in frame.

        Args:
            frame: BGR image (numpy array)

        Returns:
            list with one detection dict (unified target format).
        """
        t0 = time.monotonic() if 'time' in dir() else None
        h, w = frame.shape[:2]

        # 1. BGR -> HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 2. HSV threshold for yellow
        lower = np.array([self.h_min, self.s_min, self.v_min], dtype=np.uint8)
        upper = np.array([self.h_max, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        # 3. Morphology: open then close
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_close)

        self.last_mask = mask

        # 4. Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # 5. Filter by area
        valid = []
        for c in contours:
            area = cv2.contourArea(c)
            if self.min_area <= area <= self.max_area:
                valid.append((c, area))

        detect_ms = 0.0
        if t0 is not None:
            detect_ms = (time.monotonic() - t0) * 1000.0

        # 6. No target
        if not valid:
            self.last_mask = mask
            return [{
                'status': 'LOST',
                'cx': w / 2.0, 'cy': h / 2.0,
                'err_x': 0.0, 'err_y': 0.0,
                'confidence': 0.0,
                'bbox': [0, 0, 0, 0],
                'area': 0.0,
                'mask_area': int(np.sum(mask > 0)),
                'detector_type': 'yellow_block',
                'detect_ms': round(detect_ms, 2),
            }]

        # 6. Select target
        if self.target_select == "center":
            center_x, center_y = w / 2.0, h / 2.0
            valid.sort(key=lambda item:
                       (cv2.moments(item[0])['m10'] / (cv2.moments(item[0])['m00'] + 1e-6) - center_x) ** 2 +
                       (cv2.moments(item[0])['m01'] / (cv2.moments(item[0])['m00'] + 1e-6) - center_y) ** 2)
        else:
            valid.sort(key=lambda item: item[1], reverse=True)

        contour, area = valid[0]

        # 7. Compute bbox, center, confidence
        x, y, bw, bh = cv2.boundingRect(contour)
        bbox = [x, y, x + bw, y + bh]

        M = cv2.moments(contour)
        if M['m00'] > 0:
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
        else:
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        err_x = cx - w / 2.0
        err_y = cy - h / 2.0
        confidence = min(1.0, area / (w * h * 0.25))

        return [{
            'status': 'OK',
            'cx': round(float(cx), 1),
            'cy': round(float(cy), 1),
            'err_x': round(float(err_x), 1),
            'err_y': round(float(err_y), 1),
            'confidence': round(float(confidence), 3),
            'bbox': bbox,
            'area': round(float(area), 1),
            'mask_area': int(np.sum(mask > 0)),
            'detector_type': 'yellow_block',
            'detect_ms': round(detect_ms, 2),
        }]


def draw_yellow_overlay(frame, result):
    """Draw yellow block detection overlay on frame.

    Args:
        frame: BGR image (will be modified in-place on a copy)
        result: detection dict from YellowBlockDetector.detect()

    Returns:
        overlay frame (BGR)
    """
    vis = frame.copy()
    h, w = vis.shape[:2]
    status = result.get('status', 'LOST')

    # Frame center crosshair (gray)
    fcx, fcy = w // 2, h // 2
    cv2.drawMarker(vis, (fcx, fcy), (180, 180, 180),
                   cv2.MARKER_CROSS, 30, 1)

    if status == 'OK':
        # Yellow bbox
        x1, y1, x2, y2 = result['bbox']
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Target center (yellow filled circle)
        tcx = int(result['cx'])
        tcy = int(result['cy'])
        cv2.circle(vis, (tcx, tcy), 6, (0, 255, 255), -1)

        # Line from frame center to target center
        cv2.line(vis, (fcx, fcy), (tcx, tcy), (0, 200, 200), 1)

    # Info text (top-left)
    info_lines = [
        f"status: {status}",
        f"err_x={result.get('err_x', 0):.1f}  err_y={result.get('err_y', 0):.1f}",
        f"area={result.get('area', 0):.0f}  conf={result.get('confidence', 0):.3f}",
        f"detect_ms={result.get('detect_ms', 0):.1f}",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(vis, line, (10, 25 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return vis


class ArucoDetector:
    """ArUco marker detector using OpenCV."""

    def __init__(self, dict_name="DICT_4X4_50", **kwargs):
        self.name = "aruco"
        self.dict_name = dict_name
        try:
            aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
            params = cv2.aruco.DetectorParameters()
            self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        except Exception as e:
            print(f"[WARNING] ArUco init failed: {e}")
            self._detector = None

    def detect(self, frame):
        if self._detector is None:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        corners, ids, _ = self._detector.detectMarkers(gray)

        if ids is None or len(ids) == 0:
            return []

        results = []
        for marker_corners, marker_id in zip(corners, ids):
            c = marker_corners.reshape(-1, 2)
            cx = float(np.mean(c[:, 0]))
            cy = float(np.mean(c[:, 1]))
            x1, y1 = int(np.min(c[:, 0])), int(np.min(c[:, 1]))
            x2, y2 = int(np.max(c[:, 0])), int(np.max(c[:, 1]))
            results.append({
                'cx': cx, 'cy': cy,
                'confidence': 1.0,
                'bbox': (x1, y1, x2, y2),
                'status': 'OK',
                'tag_id': int(marker_id[0]),
            })
        return results


class AprilTagDetector:
    """AprilTag detector using pupil-apriltags."""

    def __init__(self, family="tag36h11", **kwargs):
        self.name = "apriltag"
        self.family = family
        self._detector = None
        try:
            import pupil_apriltags
            self._detector = pupil_apriltags.Detector(families=family)
        except ImportError:
            try:
                import apriltag
                self._detector = apriltag.Detector(apriltag.DetectorOptions(families=family))
            except ImportError:
                print("[WARNING] No AprilTag library available (pupil-apriltags or apriltag)")

    def detect(self, frame):
        if self._detector is None:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        results_raw = self._detector.detect(gray)

        results = []
        for r in results_raw:
            cx = float(r.center[0])
            cy = float(r.center[1])
            c = r.corners
            x1, y1 = int(np.min(c[:, 0])), int(np.min(c[:, 1]))
            x2, y2 = int(np.max(c[:, 0])), int(np.max(c[:, 1]))
            margin = float(r.decision_margin) if hasattr(r, 'decision_margin') else 0.0
            results.append({
                'cx': cx, 'cy': cy,
                'confidence': min(margin / 100.0, 1.0),
                'bbox': (x1, y1, x2, y2),
                'status': 'OK',
                'tag_id': int(r.tag_id),
                'margin': margin,
            })
        return results
