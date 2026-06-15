#!/usr/bin/env python3
"""
YOLOv8 CPU Verification Test for Q6A Vision Setup.

NOTE: This is for functional verification only.
For production real-time inference, use QAI AppBuilder / QNN / NPU.
"""

import argparse
import sys
import os
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import open_camera, fourcc_str


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 CPU Test")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model (default: yolov8n.pt)")
    parser.add_argument("--device", default=None, help="Camera device (default: auto-detect)")
    parser.add_argument("--fourcc", default="MJPG", help="FOURCC format (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument("--imgsz", type=int, default=320, help="Inference image size (default: 320)")
    parser.add_argument("--show", action="store_true", help="Show live preview")
    parser.add_argument("--save", action="store_true", help="Save detection frame")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames (default: 100)")
    args = parser.parse_args()

    # Load YOLOv8 model
    try:
        from ultralytics import YOLO
        print(f"[INFO] Loading model: {args.model}")
        model = YOLO(args.model)
        print(f"[OK] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load YOLOv8 model: {e}")
        print("[ERROR] Install ultralytics: pip install ultralytics")
        sys.exit(1)

    # Open camera
    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
    if cap is None:
        sys.exit(1)

    print(f"[INFO] Inference image size: {args.imgsz}x{args.imgsz}")
    print(f"[INFO] Processing {args.frames} frames...")

    frame_count = 0
    saved = False
    start_time = time.monotonic()
    infer_times = []

    try:
        while frame_count < args.frames:
            ret, frame = cap.read()
            if not ret:
                print(f"[ERROR] Failed to read frame {frame_count}")
                break

            frame_count += 1

            # Resize for inference
            infer_frame = cv2.resize(frame, (args.imgsz, args.imgsz))

            # Run inference
            t0 = time.monotonic()
            results = model(infer_frame, verbose=False)
            infer_ms = (time.monotonic() - t0) * 1000
            infer_times.append(infer_ms)

            # Count detections
            det_count = 0
            if results and len(results) > 0:
                det_count = len(results[0].boxes) if results[0].boxes is not None else 0

            # Print stats periodically
            if frame_count % 10 == 0:
                elapsed = time.monotonic() - start_time
                capture_fps = frame_count / elapsed
                avg_infer = np.mean(infer_times[-10:])
                loop_fps = 1000 / (avg_infer + 33)  # ~33ms capture
                print(f"[PERF] frame={frame_count} capture_fps={capture_fps:.1f} "
                      f"infer_ms={avg_infer:.1f} loop_fps={loop_fps:.1f} detections={det_count}")

            if args.show:
                # Draw results on original frame
                if results and len(results) > 0:
                    annotated = results[0].plot()
                    # Scale back to original size
                    annotated = cv2.resize(annotated, (w, h))
                else:
                    annotated = frame
                cv2.imshow("YOLOv8 CPU", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[INFO] User quit")
                    break

            if args.save and not saved and det_count > 0:
                save_path = os.path.expanduser("~/q6a_vision_setup/logs/yolo_cpu_detect.jpg")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                if results and len(results) > 0:
                    annotated = results[0].plot()
                    cv2.imwrite(save_path, annotated)
                else:
                    cv2.imwrite(save_path, frame)
                print(f"[INFO] Saved detection frame to: {save_path}")
                saved = True

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")

    # Final stats
    elapsed = time.monotonic() - start_time
    avg_infer = np.mean(infer_times) if infer_times else 0
    print(f"\n{'='*60}")
    print(f"YOLOv8 CPU Test Results")
    print(f"{'='*60}")
    print(f"Model:          {args.model}")
    print(f"Inference size: {args.imgsz}x{args.imgsz}")
    print(f"Frames:         {frame_count}")
    print(f"Elapsed:        {elapsed:.2f}s")
    print(f"Capture FPS:    {frame_count/elapsed:.1f}")
    print(f"Avg infer_ms:   {avg_infer:.1f}")
    print(f"Est loop FPS:   {1000/(avg_infer+33):.1f}")
    print(f"{'='*60}")
    print(f"\n[NOTE] YOLOv8 CPU is for verification only.")
    print(f"[NOTE] For production, use QAI AppBuilder / QNN / NPU.")

    cap.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
