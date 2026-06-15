#!/usr/bin/env python3
"""
Capture real camera frames for E2025 offline testing.

Saves images at regular intervals with timestamp and camera metadata.

Usage:
    python3 capture_e2025_samples.py --device /dev/video2 --count 20 --interval 0.5
    python3 capture_e2025_samples.py --device /dev/video0 --width 640 --height 480 --fps 100 --show
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup/vision_app"))
from camera_utils import fourcc_str


def main():
    parser = argparse.ArgumentParser(description="Capture E2025 sample frames")
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=100)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--count", type=int, default=20, help="Number of frames to save")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between saves")
    parser.add_argument("--show", action="store_true", help="Show live preview")
    args = parser.parse_args()

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.expanduser("~/q6a_vision_setup/dataset/e2025_real")
    os.makedirs(out_dir, exist_ok=True)

    # Open camera
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open {args.device}")
        sys.exit(1)

    fourcc_code = cv2.VideoWriter_fourcc(*args.fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[CAMERA] {args.device}: {actual_w}x{actual_h} {actual_fourcc} {actual_fps:.0f}fps")
    print(f"[OUTPUT] {out_dir}")
    print(f"[CONFIG] count={args.count} interval={args.interval}s")
    print()

    # Warm up
    for _ in range(10):
        cap.read()

    saved = 0
    for i in range(args.count):
        ret, frame = cap.read()
        if not ret:
            print(f"  [{i+1}] read failed, skipping")
            time.sleep(0.1)
            continue

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"e2025_{ts}.jpg"
        filepath = os.path.join(out_dir, filename)
        cv2.imwrite(filepath, frame)

        # Save metadata
        meta = {
            "filename": filename,
            "timestamp": datetime.now().isoformat(),
            "device": args.device,
            "width": actual_w,
            "height": actual_h,
            "fourcc": actual_fourcc,
            "fps": actual_fps,
            "frame_index": i,
        }
        meta_path = os.path.join(out_dir, f"e2025_{ts}.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        saved += 1
        print(f"  [{i+1}/{args.count}] {filename}")

        if args.show:
            cv2.imshow("capture", frame)
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break

        if i < args.count - 1:
            time.sleep(args.interval)

    cap.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"\n[OK] Saved {saved} frames to {out_dir}")


if __name__ == "__main__":
    main()
