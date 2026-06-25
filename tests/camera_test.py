#!/usr/bin/env python3
import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import cv2

from vision_framework.camera.camera_utils import (
    auto_detect_camera,
    build_gstreamer_mjpeg_pipeline,
    fourcc_str,
)


def test_camera(device, fourcc, width, height, fps, show, save, frames,
                backend="gstreamer", gst_decoder="nvv4l2decoder"):
    print(f"[INFO] opening camera: {device}")
    print(f"[INFO] requested: {width}x{height} {fourcc} {fps}fps")
    backend = backend.lower()
    if backend in ("gst", "gstreamer"):
        pipeline = build_gstreamer_mjpeg_pipeline(
            device, width, height, fps, decoder=gst_decoder)
        print(f"[INFO] GStreamer pipeline: {pipeline}")
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] cannot open camera: {device}")
        return 1

    if backend in ("gst", "gstreamer"):
        actual_fourcc = fourcc
        actual_w = width
        actual_h = height
        actual_fps = float(fps)
    else:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
    print(f"[INFO] actual: {actual_w}x{actual_h} {actual_fourcc} {actual_fps:.1f}fps")

    for _ in range(5):
        ret, _ = cap.read()
        if not ret:
            print("[ERROR] warm-up frame read failed")
            cap.release()
            return 1

    first = None
    count = 0
    t0 = time.monotonic()
    while count < frames:
        ret, frame = cap.read()
        if not ret:
            print(f"[ERROR] failed at frame {count + 1}")
            break
        if first is None:
            first = frame.copy()
        count += 1
        if show:
            cv2.imshow("Jetson Camera Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    elapsed = time.monotonic() - t0
    measured = count / elapsed if elapsed > 0 else 0.0

    print("\n=== Camera Test Results ===")
    print(f"Device:       {device}")
    print(f"FOURCC:       {actual_fourcc}")
    print(f"Resolution:   {actual_w}x{actual_h}")
    print(f"Frames:       {count}")
    print(f"Elapsed:      {elapsed:.2f}s")
    print(f"Measured FPS: {measured:.1f}")

    if save and first is not None:
        save_path = os.path.expanduser("~/jetson_vision_setup/logs/camera_frame.jpg")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, first)
        print(f"[OK] saved first frame: {save_path}")

    cap.release()
    if show:
        cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(description="Jetson camera capture test")
    parser.add_argument("--device", default=None)
    parser.add_argument("--backend", choices=["v4l2", "opencv", "gstreamer", "gst"],
                        default="gstreamer")
    parser.add_argument("--gst-decoder", choices=["nvv4l2decoder", "jpegdec"],
                        default="nvv4l2decoder")
    parser.add_argument("--no-auto-device", action="store_true")
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=400)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    device = args.device
    if device is None and not args.no_auto_device:
        print("[CAMERA] auto-detecting camera...")
        device, name = auto_detect_camera(args.fourcc, args.width, args.height, args.fps)
        if device is None:
            print("[ERROR] no camera found")
            return 1
        print(f"[CAMERA] selected {device}: {name}")
    elif device is None:
        print("[ERROR] --device is required when --no-auto-device is set")
        return 1

    return test_camera(device, args.fourcc, args.width, args.height, args.fps,
                       args.show, args.save, args.frames,
                       backend=args.backend, gst_decoder=args.gst_decoder)


if __name__ == "__main__":
    raise SystemExit(main())
