#!/usr/bin/env python3
"""
Camera Calibration Image Capture for Q6A Vision Setup.
"""

import argparse
import sys
import os
import time
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vision_app'))
from camera_utils import open_camera


def main():
    parser = argparse.ArgumentParser(description="Capture Calibration Images")
    parser.add_argument("--device", default=None, help="Camera device (default: auto-detect)")
    parser.add_argument("--fourcc", default="MJPG", help="FOURCC format (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument("--out-dir", default="~/q6a_vision_setup/calib_images", help="Output directory")
    parser.add_argument("--interval", type=float, default=None, help="Auto-capture interval in seconds")
    parser.add_argument("--count", type=int, default=30, help="Number of images to capture in auto mode (default: 30)")
    parser.add_argument("--show", action="store_true", help="Show preview window")
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Count existing images
    existing = sorted([f for f in os.listdir(out_dir) if f.startswith("calib_") and f.endswith(".jpg")])
    img_count = len(existing)

    # Open camera
    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
    if cap is None:
        sys.exit(1)

    print(f"[INFO] Output directory: {out_dir}")
    print(f"[INFO] Existing images: {img_count}")

    if args.interval is not None:
        # Auto-capture mode
        print(f"[INFO] Auto-capture mode: {args.count} images, {args.interval}s interval")
        print(f"[INFO] Press Ctrl+C to stop")
        
        captured = 0
        try:
            while captured < args.count:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break

                if args.show:
                    cv2.imshow("Calibration Capture", frame)
                    cv2.waitKey(1)

                img_count += 1
                filename = f"calib_{img_count:04d}.jpg"
                filepath = os.path.join(out_dir, filename)
                cv2.imwrite(filepath, frame)
                print(f"[CAPTURE] {filename}")
                captured += 1

                time.sleep(args.interval)

        except KeyboardInterrupt:
            print(f"\n[INFO] Stopped. Captured {captured} images.")

    else:
        # Manual mode
        print(f"[INFO] Manual mode:")
        print(f"[INFO]   Press 's' to save frame")
        print(f"[INFO]   Press 'q' to quit")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break

                if args.show:
                    # Add instructions on frame
                    display = frame.copy()
                    cv2.putText(display, "Press 's' to save, 'q' to quit", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow("Calibration Capture", display)
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('s'):
                        img_count += 1
                        filename = f"calib_{img_count:04d}.jpg"
                        filepath = os.path.join(out_dir, filename)
                        cv2.imwrite(filepath, frame)
                        print(f"[CAPTURE] {filename}")
                    elif key == ord('q'):
                        print("[INFO] User quit")
                        break
                else:
                    # Without display, just wait for input
                    cmd = input("[INFO] Press Enter to capture, 'q' to quit: ").strip()
                    if cmd.lower() == 'q':
                        break
                    img_count += 1
                    filename = f"calib_{img_count:04d}.jpg"
                    filepath = os.path.join(out_dir, filename)
                    cv2.imwrite(filepath, frame)
                    print(f"[CAPTURE] {filename}")

        except KeyboardInterrupt:
            print(f"\n[INFO] Interrupted by user")

    print(f"\n[DONE] Total images in {out_dir}: {img_count}")
    cap.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
