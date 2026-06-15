#!/usr/bin/env python3
"""
Camera Test Script for Q6A Vision Setup
Tests camera capture, resolution, FPS, and frame saving.
Supports auto-detection of USB camera devices.
"""

import argparse
import os
import sys
import time

try:
    import cv2
except ImportError:
    print("[ERROR] OpenCV (cv2) not installed. Run: pip install opencv-python")
    sys.exit(1)


CAMERA_KEYWORDS = ["USB Camera", "1080P", "UVC", "Camera"]


def fourcc_str(code):
    """Convert FOURCC int to 4-char string."""
    return "".join([chr((code >> 8 * i) & 0xFF) for i in range(4)])


def _probe_device_name(dev_path):
    """Read V4L2 device name from sysfs."""
    try:
        basename = os.path.basename(dev_path)
        sysfs = f"/sys/class/video4linux/{basename}/name"
        if os.path.isfile(sysfs):
            with open(sysfs) as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def auto_detect_camera(fourcc="MJPG", width=1280, height=720, fps=30):
    """Scan /dev/video0-9 and return the best camera device path and name.

    Returns:
        (device_path, device_name) or (None, None) if nothing found.
    """
    candidates = []

    for i in range(10):
        dev = f"/dev/video{i}"
        if not os.path.exists(dev):
            continue

        name = _probe_device_name(dev)

        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue

        fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)

        ok_count = 0
        for _ in range(10):
            ret, _ = cap.read()
            if ret:
                ok_count += 1
        cap.release()

        if ok_count < 8:
            continue

        score = 0
        name_lower = name.lower()
        for kw in CAMERA_KEYWORDS:
            if kw.lower() in name_lower:
                score += 10
        for bad in ["venus", "encoder", "decoder", "codec"]:
            if bad in name_lower:
                score -= 100

        candidates.append((score, dev, name))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: (-x[0], x[1]))
    best = candidates[0]
    return best[1], best[2]


def test_camera(device: str, fourcc: str, width: int, height: int, fps: int,
                show: bool, save: bool, num_frames: int = 300):
    """Open camera and test capture parameters."""

    print(f"[INFO] Opening camera: {device}")
    print(f"[INFO] Requested FOURCC: {fourcc}")
    print(f"[INFO] Requested: {width}x{height} @ {fps} FPS")

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {device}")
        print("[HINT] Check:")
        print("  - ls /dev/video*")
        print("  - Is the camera connected?")
        print("  - Do you have permission? (user in 'video' group?)")
        sys.exit(1)

    # Set FOURCC before resolution
    fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)

    # Set resolution and FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Read back actual parameters
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[INFO] Actual FOURCC:    {fourcc_str(actual_fourcc)}")
    print(f"[INFO] Actual resolution: {actual_w}x{actual_h}")
    print(f"[INFO] Actual FPS reported by driver: {actual_fps:.1f}")

    # Warm up - discard first few frames
    print("[INFO] Warming up (5 frames)...")
    for _ in range(5):
        ret, _ = cap.read()
        if not ret:
            print("[ERROR] Failed to read warm-up frame")
            cap.release()
            sys.exit(1)

    # Capture frames and measure real FPS
    print(f"[INFO] Capturing {num_frames} frames to measure real FPS...")
    frame_count = 0
    saved_frame = None
    start_time = time.monotonic()

    while frame_count < num_frames:
        ret, frame = cap.read()
        if not ret:
            print(f"[ERROR] Failed to read frame {frame_count + 1}")
            break
        frame_count += 1
        if frame_count == 1:
            saved_frame = frame.copy()

        if show:
            cv2.imshow("Q6A Camera Test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] User pressed 'q', stopping early")
                break

    elapsed = time.monotonic() - start_time
    measured_fps = frame_count / elapsed if elapsed > 0 else 0

    print(f"\n=== Camera Test Results ===")
    print(f"Device:       {device}")
    print(f"FOURCC:       {fourcc_str(actual_fourcc)}")
    print(f"Resolution:   {actual_w}x{actual_h}")
    print(f"Frames:       {frame_count}")
    print(f"Elapsed:      {elapsed:.2f}s")
    print(f"Measured FPS: {measured_fps:.1f}")

    # Save frame if requested
    if save and saved_frame is not None:
        save_path = os.path.expanduser("~/q6a_vision_setup/logs/camera_frame.jpg")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, saved_frame)
        print(f"[INFO] Saved first frame to: {save_path}")

    cap.release()
    if show:
        cv2.destroyAllWindows()

    print("\n[DONE] Camera test complete.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Q6A Camera Test")
    parser.add_argument("--device", default=None,
                        help="Camera device path (default: auto-detect)")
    parser.add_argument("--auto-device", action="store_true", default=True,
                        help="Auto-detect camera device (default: enabled)")
    parser.add_argument("--no-auto-device", dest="auto_device",
                        action="store_false",
                        help="Disable auto-detection, require --device")
    parser.add_argument("--fourcc", default="MJPG",
                        help="Camera pixel format FOURCC (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280,
                        help="Requested width (default: 1280)")
    parser.add_argument("--height", type=int, default=720,
                        help="Requested height (default: 720)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Requested FPS (default: 30)")
    parser.add_argument("--show", action="store_true",
                        help="Show live preview window")
    parser.add_argument("--save", action="store_true",
                        help="Save first frame to logs/camera_frame.jpg")

    args = parser.parse_args()

    # Camera selection
    device_path = args.device
    device_name = ""

    if device_path is None and args.auto_device:
        print("[CAMERA] Auto-detecting camera...")
        device_path, device_name = auto_detect_camera(
            fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
        if device_path is None:
            print("[ERROR] No camera found. Plug in a USB camera or use --device.")
            sys.exit(1)
        print(f"[CAMERA] selected {device_path}: {device_name}")
    elif device_path is None:
        print("[ERROR] No --device specified and --no-auto-device is set.")
        sys.exit(1)

    test_camera(device_path, args.fourcc, args.width, args.height, args.fps,
                args.show, args.save)


if __name__ == "__main__":
    main()
