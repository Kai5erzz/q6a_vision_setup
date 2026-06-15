#!/usr/bin/env python3
"""
Camera Clarity Benchmark - test multiple modes and score sharpness.

Runs each resolution/fps/fourcc combination for a few seconds,
measures Laplacian variance (sharpness), brightness, and actual fps.

Usage:
    python3 camera_clarity_benchmark.py --device /dev/video2 --save-samples
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup/vision_app"))
from camera_utils import fourcc_str


DEFAULT_MODES = [
    (1280, 720, "MJPG", 60),
    (1280, 720, "MJPG", 30),
    (1280, 1024, "MJPG", 30),
    (1280, 720, "YUYV", 60),
    (1280, 720, "YUYV", 30),
]


def laplacian_var(gray):
    """Compute Laplacian variance - higher = sharper."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def test_mode(dev, w, h, fourcc, fps, duration, save_dir, mode_idx):
    """Test a single camera mode. Returns stats dict or None."""
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open {dev}")
        return None

    fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    # Read back actual settings
    actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    # Warm up
    warm_end = time.monotonic() + 0.5
    while time.monotonic() < warm_end:
        cap.read()

    # Collect
    sharpness_vals = []
    brightness_vals = []
    read_times = []
    frame_count = 0
    best_frame = None
    best_sharpness = 0
    start = time.monotonic()
    deadline = start + duration

    while time.monotonic() < deadline:
        t0 = time.monotonic()
        ret, frame = cap.read()
        t1 = time.monotonic()
        if not ret:
            continue

        frame_count += 1
        read_times.append((t1 - t0) * 1000.0)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp = laplacian_var(gray)
        bright = float(np.mean(gray))

        sharpness_vals.append(sharp)
        brightness_vals.append(bright)

        if sharp > best_sharpness:
            best_sharpness = sharp
            best_frame = frame.copy()

    elapsed = time.monotonic() - start
    cap.release()

    if frame_count == 0:
        return None

    read_fps = frame_count / elapsed
    arr_s = np.array(sharpness_vals)
    arr_b = np.array(brightness_vals)
    arr_r = np.array(read_times)

    # Save sample
    sample_path = ""
    if save_dir and best_frame is not None:
        fname = f"clarity_{mode_idx:02d}_{actual_w}x{actual_h}_{actual_fourcc}_{int(actual_fps)}fps.jpg"
        sample_path = os.path.join(save_dir, fname)
        cv2.imwrite(sample_path, best_frame)

    return {
        'timestamp': datetime.now().isoformat(),
        'device': dev,
        'requested_mode': f"{w}x{h} {fourcc} {fps}fps",
        'actual_resolution': f"{actual_w}x{actual_h}",
        'actual_fourcc': actual_fourcc,
        'actual_v4l2_fps': actual_fps,
        'read_fps': round(read_fps, 1),
        'avg_read_ms': round(float(np.mean(arr_r)), 2),
        'laplacian_var': round(float(np.mean(arr_s)), 1),
        'laplacian_max': round(float(np.max(arr_s)), 1),
        'laplacian_min': round(float(np.min(arr_s)), 1),
        'brightness_mean': round(float(np.mean(arr_b)), 1),
        'brightness_std': round(float(np.std(arr_b)), 1),
        'frame_shape': f"{actual_w}x{actual_h}",
        'total_frames': frame_count,
        'duration_s': round(elapsed, 2),
        'sample_path': sample_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Camera Clarity Benchmark")
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--fourcc", default=None)
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--save-samples", action="store_true", default=True)
    parser.add_argument("--no-samples", dest="save_samples", action="store_false")
    parser.add_argument("--preview-scale", type=float, default=0.5)
    args = parser.parse_args()

    # If explicit mode given, test only that; otherwise test all defaults
    if args.width and args.height and args.fourcc and args.fps:
        modes = [(args.width, args.height, args.fourcc, args.fps)]
    else:
        modes = DEFAULT_MODES

    save_dir = ""
    if args.save_samples:
        save_dir = os.path.expanduser("~/q6a_vision_setup/logs/clarity_samples")
        os.makedirs(save_dir, exist_ok=True)

    csv_path = os.path.expanduser("~/q6a_vision_setup/logs/camera_clarity_benchmark.csv")

    print("=" * 60)
    print(" Camera Clarity Benchmark")
    print(f" {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"Device:   {args.device}")
    print(f"Duration: {args.duration}s per mode")
    print(f"Modes:    {len(modes)}")
    print()

    all_results = []
    for idx, (w, h, fourcc, fps) in enumerate(modes):
        print(f"[{idx+1}/{len(modes)}] {w}x{h} {fourcc} {fps}fps ...", end=" ", flush=True)
        result = test_mode(args.device, w, h, fourcc, fps, args.duration, save_dir, idx)
        if result:
            all_results.append(result)
            print(f"OK | read_fps={result['read_fps']} "
                  f"sharpness={result['laplacian_var']:.1f} "
                  f"brightness={result['brightness_mean']:.1f}")
        else:
            print("FAILED")

    # Save CSV
    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[OK] CSV saved: {csv_path}")

    # Summary
    if len(all_results) > 1:
        print("\n" + "=" * 60)
        print(" SUMMARY (sorted by sharpness)")
        print("=" * 60)
        ranked = sorted(all_results, key=lambda r: r['laplacian_var'], reverse=True)
        for i, r in enumerate(ranked):
            marker = " <<<" if i == 0 else ""
            print(f"  {i+1}. {r['requested_mode']:30s} "
                  f"sharp={r['laplacian_var']:8.1f} "
                  f"bright={r['brightness_mean']:6.1f} "
                  f"fps={r['read_fps']:5.1f}{marker}")
        print(f"\n[INFO] Best sharpness: {ranked[0]['requested_mode']} "
              f"(laplacian_var={ranked[0]['laplacian_var']:.1f})")
        if save_dir:
            print(f"[INFO] Samples in: {save_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
