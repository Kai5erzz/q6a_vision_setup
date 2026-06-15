#!/usr/bin/env python3
"""
Dataset Capture Tool for Q6A Vision Setup.
"""

import argparse
import sys
import os
import time
import csv
import cv2
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vision_app'))
from camera_utils import open_camera, fourcc_str


def main():
    parser = argparse.ArgumentParser(description="Dataset Capture Tool")
    parser.add_argument("--device", default=None, help="Camera device (default: auto-detect)")
    parser.add_argument("--fourcc", default="MJPG", help="FOURCC format (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument("--out-dir", default="~/q6a_vision_setup/dataset/raw", help="Output directory")
    parser.add_argument("--label", default="default", help="Label for captured images (default: default)")
    parser.add_argument("--interval", type=float, default=1.0, help="Capture interval in seconds (default: 1.0)")
    parser.add_argument("--count", type=int, default=50, help="Number of images to capture (default: 50)")
    parser.add_argument("--show", action="store_true", help="Show preview window")
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.out_dir)
    label_dir = os.path.join(out_dir, args.label)
    os.makedirs(label_dir, exist_ok=True)

    # Open camera
    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
    if cap is None:
        sys.exit(1)

    # CSV metadata file
    csv_path = os.path.join(out_dir, "metadata.csv")
    csv_exists = os.path.exists(csv_path)

    print(f"[INFO] Output directory: {label_dir}")
    print(f"[INFO] Label: {args.label}")
    print(f"[INFO] Capturing {args.count} images, {args.interval}s interval")
    print(f"[INFO] Press Ctrl+C to stop early")

    captured = 0
    fourcc_str_val = args.fourcc

    try:
        with open(csv_path, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            if not csv_exists:
                writer.writerow(['filename', 'timestamp', 'label', 'width', 'height', 'device', 'fourcc'])

            while captured < args.count:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break

                captured += 1
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"{args.label}_{timestamp}_{captured:04d}.jpg"
                filepath = os.path.join(label_dir, filename)

                cv2.imwrite(filepath, frame)
                writer.writerow([filename, timestamp, args.label, w, h, dev_path, fourcc_str_val])
                print(f"[CAPTURE] {filename}")

                if args.show:
                    cv2.imshow("Dataset Capture", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("[INFO] User quit")
                        break

                time.sleep(args.interval)

    except KeyboardInterrupt:
        print(f"\n[INFO] Stopped. Captured {captured} images.")

    print(f"\n[DONE] Captured {captured} images to {label_dir}")
    print(f"[INFO] Metadata: {csv_path}")
    cap.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
