#!/usr/bin/env python3
"""
OpenCV high-speed camera sampling benchmark.

Measures actual read_fps using cv2.VideoCapture with V4L2 backend.
No display, no Web, no decode overhead beyond what OpenCV does internally.

Usage:
    python3 highspeed_opencv_benchmark.py --device /dev/video2 --width 640 --height 480 --fps 400 --fourcc MJPG
    python3 highspeed_opencv_benchmark.py --device /dev/video2 --width 1280 --height 720 --fps 200 --fourcc MJPG --duration 10
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))
from vision_framework.camera.camera_utils import open_capture, resolve_v4l2_mode  # noqa: E402


def fourcc_str(code):
    """Convert FOURCC int to 4-char string."""
    return "".join([chr((code >> 8 * i) & 0xFF) for i in range(4)])


def main():
    parser = argparse.ArgumentParser(description="OpenCV High-Speed Camera Benchmark")
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=400)
    parser.add_argument("--fourcc", default="MJPG", help="MJPG or YUYV")
    parser.add_argument("--duration", type=int, default=10, help="seconds")
    parser.add_argument("--backend", default="auto", choices=["auto", "gstreamer", "v4l2"])
    parser.add_argument("--read-mode", default="decode", choices=["raw", "decode"],
                        help="raw=grab only, decode=grab+retrieve")
    parser.add_argument("--save-sample", default=None, help="Save a sample frame to this path")
    parser.add_argument("--buffer-size", type=int, default=1)
    args = parser.parse_args()

    print("=" * 60)
    print(" OpenCV High-Speed Camera Benchmark")
    print(f" {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"Device:     {args.device}")
    print(f"Mode:       {args.width}x{args.height} @ {args.fourcc} {args.fps}fps")
    print(f"Duration:   {args.duration}s")
    print(f"Read mode:  {args.read_mode}")
    print(f"Backend:    {args.backend}")
    print(f"Buffer:     {args.buffer_size}")
    print()

    # Open camera
    cap, backend_used, _pipeline = open_capture(
        args.device,
        fourcc=args.fourcc,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.backend,
    )
    if cap is None:
        print(f"[ERROR] Cannot open {args.device} with backend={args.backend}")
        sys.exit(1)

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, args.buffer_size)
    except Exception:
        pass

    # Read actual settings
    if backend_used == "gstreamer":
        mode = resolve_v4l2_mode(args.device, args.fourcc, args.width, args.height, args.fps)
        actual_fourcc = mode["fourcc"]
        actual_w = int(mode["width"])
        actual_h = int(mode["height"])
        actual_fps = float(mode["fps"])
    else:
        actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Actual:     {actual_w}x{actual_h} @ {actual_fourcc} {actual_fps:.1f}fps backend={backend_used}")

    # Warm up
    print("Warming up (1s)...")
    warm_end = time.monotonic() + 1.0
    while time.monotonic() < warm_end:
        if args.read_mode == "raw":
            cap.grab()
        else:
            cap.read()
    print("Warm up done.\n")

    # Benchmark
    print(f"Running benchmark for {args.duration}s...")
    frame_count = 0
    grab_count = 0
    read_times = []
    start = time.monotonic()
    deadline = start + args.duration
    last_frame = None

    while time.monotonic() < deadline:
        t0 = time.monotonic()
        if args.read_mode == "raw":
            ok = cap.grab()
            grab_count += 1
        else:
            ok, frame = cap.read()
            if ok:
                last_frame = frame
        t1 = time.monotonic()

        if ok:
            frame_count += 1
            read_times.append((t1 - t0) * 1000.0)  # ms

    elapsed = time.monotonic() - start
    cap.release()

    # Statistics
    read_fps = frame_count / elapsed if elapsed > 0 else 0
    arr = np.array(read_times) if read_times else np.array([0])
    avg_ms = float(np.mean(arr))
    max_ms = float(np.max(arr))
    min_ms = float(np.min(arr))
    p95_ms = float(np.percentile(arr, 95)) if len(arr) > 1 else max_ms

    # Frame shape
    if last_frame is not None:
        shape = f"{last_frame.shape[1]}x{last_frame.shape[0]}x{last_frame.shape[2]}"
    else:
        shape = "N/A"

    print("\n" + "=" * 60)
    print(" RESULTS")
    print("=" * 60)
    print(f"Requested FPS:   {args.fps}")
    print(f"Actual V4L2 FPS: {actual_fps:.1f}")
    print(f"Total frames:    {frame_count}")
    print(f"Elapsed:         {elapsed:.2f}s")
    print(f"Read FPS:        {read_fps:.1f}")
    print(f"Avg read time:   {avg_ms:.2f} ms")
    print(f"Min read time:   {min_ms:.2f} ms")
    print(f"Max read time:   {max_ms:.2f} ms")
    print(f"P95 read time:   {p95_ms:.2f} ms")
    print(f"Frame shape:     {shape}")

    # Rough drop/dup estimate
    expected = args.fps * args.duration
    if expected > 0:
        ratio = frame_count / expected
        if ratio < 0.95:
            print(f"Dropped frames:  ~{int(expected - frame_count)} ({(1-ratio)*100:.1f}%)")
        elif ratio > 1.05:
            print(f"Dup/read-ahead:  ~{int(frame_count - expected)} extra reads")
        else:
            print(f"Frame rate OK:   {ratio:.2f}x expected")

    # Save sample
    if args.save_sample and last_frame is not None:
        cv2.imwrite(args.save_sample, last_frame)
        print(f"\nSample saved: {args.save_sample}")

    # Save CSV
    log_dir = os.path.expanduser("~/q6a_vision_setup/logs")
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, "highspeed_opencv_benchmark.csv")

    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "timestamp", "device", "width", "height", "fourcc",
                "requested_fps", "actual_v4l2_fps", "read_fps",
                "total_frames", "duration_s",
                "avg_read_ms", "min_read_ms", "max_read_ms", "p95_read_ms",
                "frame_shape", "read_mode", "backend",
            ])
        writer.writerow([
            datetime.now().isoformat(), args.device, actual_w, actual_h,
            actual_fourcc, args.fps, actual_fps, f"{read_fps:.1f}",
            frame_count, f"{elapsed:.2f}",
            f"{avg_ms:.2f}", f"{min_ms:.2f}", f"{max_ms:.2f}", f"{p95_ms:.2f}",
            shape, args.read_mode, backend_used,
        ])

    print(f"\n[OK] CSV appended: {csv_path}")


if __name__ == "__main__":
    main()
