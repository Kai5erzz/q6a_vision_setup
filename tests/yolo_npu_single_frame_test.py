#!/usr/bin/env python3
"""
YOLO NPU Single Frame Test

Runs one frame through the NPU YOLO detector and saves the result.

Usage:
    source ~/q6a_vision_setup/npu/venv_qai238/bin/activate
    source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh
    python3 ~/q6a_vision_setup/tests/yolo_npu_single_frame_test.py
"""

import os
import sys
import traceback

# Add vision_app to path
sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup/vision_app"))

try:
    import cv2
    import numpy as np
except ImportError:
    print("[ERROR] cv2/numpy not available in this venv")
    sys.exit(1)


def auto_detect_camera(fourcc="MJPG", width=1280, height=720, fps=30):
    """Simple camera auto-detection."""
    for i in range(10):
        dev = f"/dev/video{i}"
        if not os.path.exists(dev):
            continue
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue
        fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        ok = 0
        for _ in range(5):
            ret, _ = cap.read()
            if ret:
                ok += 1
        if ok >= 4:
            return cap, dev
        cap.release()
    return None, None


def main():
    print("=" * 60)
    print(" YOLO NPU Single Frame Test")
    print("=" * 60)
    print()

    # Check environment
    qnn_root = os.environ.get("QNN_SDK_ROOT", "")
    if not qnn_root:
        print("[ERROR] QNN_SDK_ROOT not set.")
        print("  Run: source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh")
        sys.exit(1)
    print(f"[ENV] QNN_SDK_ROOT={qnn_root}")

    # Import detector
    try:
        from npu_yolo_detector import YoloNpuDetector
        print("[OK] YoloNpuDetector imported")
    except Exception as e:
        print(f"[ERROR] Cannot import YoloNpuDetector: {e}")
        traceback.print_exc()
        sys.exit(1)
    print()

    # Detect camera
    print("[CAMERA] Auto-detecting...")
    cap, dev = auto_detect_camera()
    if cap is None:
        print("[ERROR] No camera found")
        sys.exit(1)
    print(f"[CAMERA] Using {dev}")

    # Read one frame
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("[ERROR] Failed to read frame")
        sys.exit(1)
    print(f"[CAMERA] Frame: {frame.shape[1]}x{frame.shape[0]}")
    print()

    # Initialize detector
    print("[NPU] Initializing YoloNpuDetector (person_only=True)...")
    try:
        detector = YoloNpuDetector(person_only=True, conf=0.45, iou=0.7)
    except Exception as e:
        print(f"[ERROR] Detector init failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    if detector.error:
        print(f"[ERROR] {detector.error}")
        sys.exit(1)
    print()

    # Run detection
    print("[NPU] Running inference...")
    result = detector.detect(frame)
    print()

    # Print results
    print("=" * 60)
    print(" Results")
    print("=" * 60)
    print(f"  infer_ms:      {result['infer_ms']}")
    print(f"  status:        {result['status']}")
    print(f"  confidence:    {result['confidence']}")
    print(f"  class_name:    {result['class_name']}")
    print(f"  class_id:      {result['class_id']}")
    print(f"  cx:            {result['cx']:.1f}")
    print(f"  cy:            {result['cy']:.1f}")
    print(f"  err_x:         {result['err_x']:.1f}")
    print(f"  err_y:         {result['err_y']:.1f}")
    print(f"  bbox:          {result['bbox']}")
    print(f"  detection_count: {len(result['detections'])}")
    print(f"  npu:           {result['npu']}")
    print()

    # Draw on frame
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Centre crosshair
    cv2.drawMarker(vis, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)

    # All detections
    for d in result['detections']:
        x1, y1, x2, y2 = d['bbox']
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 1)
        label = f"{d['class_name']} {d['confidence']:.2f}"
        cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

    # Selected target
    if result['status'] == 'OK':
        x1, y1, x2, y2 = result['bbox']
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.drawMarker(vis, (int(result['cx']), int(result['cy'])), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        label = f"TARGET {result['class_name']} {result['confidence']:.2f}"
        cv2.putText(vis, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(vis, "TARGET LOST", (w // 2 - 100, h // 2 - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    # Info overlay
    info = [
        f"infer_ms={result['infer_ms']}",
        f"status={result['status']}  conf={result['confidence']:.3f}",
        f"detections={len(result['detections'])}  NPU=True",
    ]
    for i, line in enumerate(info):
        cv2.putText(vis, line, (10, 25 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Save
    out_path = os.path.expanduser("~/q6a_vision_setup/logs/yolo_npu_single_frame.jpg")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, vis)
    print(f"[OK] Saved: {out_path}")

    detector.close()
    print("[DONE]")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
