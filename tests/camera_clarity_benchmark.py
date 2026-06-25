#!/usr/bin/env python3
import argparse
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from vision_framework.camera.camera_utils import (
    build_gstreamer_mjpeg_pipeline,
    fourcc_str,
)


DEFAULT_MODES = [
    (1280, 720, "MJPG", 60),
    (1280, 720, "MJPG", 30),
    (640, 480, "MJPG", 120),
    (640, 480, "MJPG", 60),
    (1280, 720, "YUYV", 30),
]


def discover_v4l2_modes(device):
    """Read supported discrete camera modes from v4l2-ctl.

    Returns tuples of (width, height, fourcc, fps). Empty means discovery failed
    or the camera only exposes non-discrete modes that this benchmark does not
    parse yet.
    """
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "-d", device, "--list-formats-ext"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError):
        return []

    modes = []
    fourcc = None
    width = None
    height = None
    for line in out.splitlines():
        fmt_match = re.search(r"\[\d+\]: '([^']+)'", line)
        if fmt_match:
            fourcc = fmt_match.group(1)
            width = height = None
            continue
        size_match = re.search(r"Size:\s+Discrete\s+(\d+)x(\d+)", line)
        if size_match:
            width = int(size_match.group(1))
            height = int(size_match.group(2))
            continue
        fps_match = re.search(r"Interval:\s+Discrete.*\(([\d.]+)\s+fps\)", line)
        if fps_match and fourcc and width and height:
            fps = float(fps_match.group(1))
            modes.append((width, height, fourcc, fps))

    unique = {}
    for w, h, fmt, fps in modes:
        unique[(w, h, fmt, round(fps, 3))] = (w, h, fmt, fps)
    return sorted(unique.values(), key=lambda m: (
        0 if m[2] == "MJPG" else 1,
        -(m[0] * m[1]),
        -m[3],
        m[0],
        m[1],
    ))


def filter_modes(modes, width=None, height=None, fourcc=None, fps=None,
                 min_fps=None, max_modes=0):
    filtered = []
    for mode in modes:
        w, h, fmt, rate = mode
        if width is not None and w != width:
            continue
        if height is not None and h != height:
            continue
        if fourcc is not None and fmt.upper() != fourcc.upper():
            continue
        if fps is not None and abs(rate - fps) > 0.5:
            continue
        if min_fps is not None and rate < min_fps:
            continue
        filtered.append(mode)
    if max_modes and max_modes > 0:
        filtered = filtered[:max_modes]
    return filtered


def print_modes(modes):
    if not modes:
        print("[INFO] no modes found")
        return
    print("Supported modes:")
    for idx, (w, h, fourcc, fps) in enumerate(modes, 1):
        fps_text = str(int(fps)) if abs(fps - int(fps)) < 0.01 else f"{fps:.3f}"
        print(f"{idx:3d}. {w}x{h:<5d} {fourcc:<4s} {fps_text:>8s} fps")


def fps_label(fps):
    return str(int(fps)) if abs(fps - int(fps)) < 0.01 else f"{fps:.3f}"


def laplacian_var(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def test_mode(dev, w, h, fourcc, fps, duration, save_dir, idx,
              read_only=False, process_every=1,
              backend="gstreamer", gst_decoder="nvv4l2decoder"):
    backend = backend.lower()
    if backend in ("gst", "gstreamer"):
        pipeline = build_gstreamer_mjpeg_pipeline(
            dev, w, h, int(fps), decoder=gst_decoder)
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"  [ERROR] cannot open {dev}")
        return None

    if backend in ("gst", "gstreamer"):
        actual_fourcc = fourcc
        actual_w = w
        actual_h = h
        actual_fps = float(fps)
    else:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS))

    warm_end = time.monotonic() + 0.5
    while time.monotonic() < warm_end:
        cap.read()

    sharpness, brightness, read_ms = [], [], []
    best_frame = None
    best_sharp = -1
    count = 0
    processed = 0
    start = time.monotonic()
    deadline = start + duration

    while time.monotonic() < deadline:
        t0 = time.monotonic()
        ret, frame = cap.read()
        t1 = time.monotonic()
        if not ret:
            continue
        count += 1
        read_ms.append((t1 - t0) * 1000.0)
        if not read_only and count % process_every == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp = laplacian_var(gray)
            bright = float(np.mean(gray))
            processed += 1
            sharpness.append(sharp)
            brightness.append(bright)
            if sharp > best_sharp:
                best_sharp = sharp
                best_frame = frame.copy()

    elapsed = time.monotonic() - start
    cap.release()
    if count == 0:
        return None

    sample_path = ""
    if save_dir and best_frame is not None:
        sample_path = os.path.join(
            save_dir,
            f"clarity_{idx:02d}_{actual_w}x{actual_h}_{actual_fourcc}_{int(actual_fps)}fps.jpg")
        cv2.imwrite(sample_path, best_frame)

    if sharpness:
        sharp_mean = round(float(np.mean(sharpness)), 1)
        sharp_max = round(float(np.max(sharpness)), 1)
        bright_mean = round(float(np.mean(brightness)), 1)
        bright_std = round(float(np.std(brightness)), 1)
    else:
        sharp_mean = sharp_max = bright_mean = bright_std = 0.0

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": dev,
        "requested_mode": f"{w}x{h} {fourcc} {fps_label(float(fps))}fps",
        "backend": backend,
        "gst_decoder": gst_decoder if backend in ("gst", "gstreamer") else "",
        "actual_resolution": f"{actual_w}x{actual_h}",
        "actual_fourcc": actual_fourcc,
        "actual_v4l2_fps": round(actual_fps, 1),
        "read_fps": round(count / elapsed, 1),
        "opencv_read_fps": round(count / elapsed, 1),
        "avg_read_ms": round(float(np.mean(read_ms)), 2),
        "laplacian_var": sharp_mean,
        "laplacian_max": sharp_max,
        "brightness_mean": bright_mean,
        "brightness_std": bright_std,
        "total_frames": count,
        "processed_frames": processed,
        "process_every": process_every if not read_only else 0,
        "read_only": read_only,
        "duration_s": round(elapsed, 2),
        "sample_path": sample_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Jetson camera clarity benchmark")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--mode-source", choices=["auto", "v4l2", "default"],
                        default="auto",
                        help="auto uses v4l2-ctl when available, otherwise built-in defaults")
    parser.add_argument("--backend", choices=["v4l2", "opencv", "gstreamer", "gst"],
                        default="gstreamer",
                        help="capture backend used by this benchmark")
    parser.add_argument("--gst-decoder", choices=["nvv4l2decoder", "jpegdec"],
                        default="nvv4l2decoder")
    parser.add_argument("--list-modes", action="store_true",
                        help="print supported modes and exit")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--fourcc", default=None)
    parser.add_argument("--min-fps", type=float, default=None,
                        help="only test modes with FPS >= this value")
    parser.add_argument("--max-modes", type=int, default=0,
                        help="limit number of tested modes after sorting/filtering; 0 means no limit")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--read-only", action="store_true",
                        help="measure OpenCV cap.read throughput only; MJPG still gets decoded to frames")
    parser.add_argument("--process-every", type=int, default=1,
                        help="compute sharpness every N frames; use >1 to reduce benchmark CPU cost")
    parser.add_argument("--save-samples", action="store_true", default=True)
    parser.add_argument("--no-samples", dest="save_samples", action="store_false")
    args = parser.parse_args()

    explicit_mode = args.width and args.height and args.fourcc and args.fps
    if explicit_mode:
        modes = [(args.width, args.height, args.fourcc.upper(), float(args.fps))]
    else:
        discovered = []
        if args.mode_source in ("auto", "v4l2"):
            discovered = discover_v4l2_modes(args.device)
            if not discovered and args.mode_source == "v4l2":
                print("[ERROR] failed to discover modes with v4l2-ctl")
                return 1
        modes = discovered if discovered else DEFAULT_MODES
        source = "v4l2-ctl" if discovered else "built-in defaults"
        print(f"[INFO] mode source: {source}")
        modes = filter_modes(
            modes,
            width=args.width,
            height=args.height,
            fourcc=args.fourcc,
            fps=args.fps,
            min_fps=args.min_fps,
            max_modes=args.max_modes,
        )

    if args.list_modes:
        print_modes(modes)
        return 0

    if not modes:
        print("[ERROR] no modes left after filtering")
        return 1

    save_dir = ""
    if args.save_samples:
        save_dir = os.path.expanduser("~/jetson_vision_setup/logs/clarity_samples")
        os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.expanduser("~/jetson_vision_setup/logs/camera_clarity_benchmark.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    print("=" * 60)
    print(" Jetson Camera Clarity Benchmark")
    print(f" {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"Device:   {args.device}")
    print(f"Backend:  {args.backend}")
    print(f"Duration: {args.duration}s per mode")
    print()

    results = []
    for idx, mode in enumerate(modes):
        w, h, fourcc, fps = mode
        fps_text = fps_label(float(fps))
        print(f"[{idx + 1}/{len(modes)}] {w}x{h} {fourcc} {fps_text}fps ...", end=" ", flush=True)
        result = test_mode(
            args.device, w, h, fourcc, fps, args.duration, save_dir, idx,
            read_only=args.read_only,
            process_every=max(1, args.process_every),
            backend=args.backend,
            gst_decoder=args.gst_decoder,
        )
        if result:
            results.append(result)
            if args.read_only:
                print(f"OK | opencv_read_fps={result['read_fps']} avg_read_ms={result['avg_read_ms']}")
            else:
                print(f"OK | fps={result['read_fps']} sharp={result['laplacian_var']} bright={result['brightness_mean']} processed={result['processed_frames']}")
        else:
            print("FAILED")

    if results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[OK] CSV saved: {csv_path}")
        ranked = sorted(
            results,
            key=lambda r: r["read_fps"] if args.read_only else r["laplacian_var"],
            reverse=True,
        )
        print("\nSUMMARY")
        for i, row in enumerate(ranked, 1):
            mark = " <<<" if i == 1 else ""
            if args.read_only:
                print(f"{i}. {row['requested_mode']:24s} opencv_read_fps={row['read_fps']:6.1f} avg_read_ms={row['avg_read_ms']:6.2f}{mark}")
            else:
                print(f"{i}. {row['requested_mode']:24s} sharp={row['laplacian_var']:8.1f} fps={row['read_fps']:5.1f}{mark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
