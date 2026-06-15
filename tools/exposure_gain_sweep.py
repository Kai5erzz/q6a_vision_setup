#!/usr/bin/env python3
"""
Exposure & Gain Sweep - find the sharpest camera settings.

Sweeps through exposure/gain combinations using v4l2-ctl,
measures sharpness (Laplacian variance) and brightness for each.

Usage:
    python3 exposure_gain_sweep.py --device /dev/video2 --save
    python3 exposure_gain_sweep.py --device /dev/video2 --exposure-list "50,100,200,500" --gain-list "0,10,20,30"
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime

import cv2
import numpy as np


def run_cmd(cmd, timeout=3):
    """Run shell command silently."""
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception:
        pass


def get_camera_controls(dev):
    """Parse v4l2-ctl --list-ctrls to find available control names."""
    try:
        r = subprocess.run(["v4l2-ctl", "-d", dev, "--list-ctrls"],
                           capture_output=True, text=True, timeout=5)
        output = r.stdout
    except Exception:
        return {}

    controls = {}
    # Parse lines like: exposure_auto (menu)   : min=0 max=3 default=3 ...
    # Or: gain (int)    : min=0 max=100 ...
    for line in output.splitlines():
        line = line.strip()
        if not line or ':' not in line:
            continue
        name_part, rest = line.split(':', 1)
        name = name_part.strip().split('(')[0].strip().replace(' ', '_')
        # Extract min/max
        import re
        m_min = re.search(r'min=(-?\d+)', rest)
        m_max = re.search(r'max=(-?\d+)', rest)
        if m_min and m_max:
            controls[name] = {
                'min': int(m_min.group(1)),
                'max': int(m_max.group(1)),
            }
    return controls


def set_v4l2_ctrl(dev, name, value):
    """Set a V4L2 control by name."""
    try:
        subprocess.run(
            ["v4l2-ctl", "-d", dev, f"--set-ctrl={name}={value}"],
            capture_output=True, text=True, timeout=3)
    except Exception:
        pass


def capture_and_analyze(dev, w, h, fourcc, fps, n_frames=30):
    """Capture frames and return sharpness + brightness stats."""
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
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

    # Warm up
    warm_end = time.monotonic() + 0.3
    while time.monotonic() < warm_end:
        cap.read()

    sharpness_vals = []
    brightness_vals = []
    last_frame = None

    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness_vals.append(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness_vals.append(float(np.mean(gray)))
        last_frame = frame

    cap.release()

    if not sharpness_vals:
        return None

    return {
        'sharpness': float(np.mean(sharpness_vals)),
        'brightness': float(np.mean(brightness_vals)),
        'brightness_std': float(np.std(brightness_vals)),
        'frame': last_frame,
    }


def main():
    parser = argparse.ArgumentParser(description="Exposure & Gain Sweep")
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--exposure-list", default=None,
                        help="Comma-separated exposure values")
    parser.add_argument("--gain-list", default=None,
                        help="Comma-separated gain values")
    parser.add_argument("--save", action="store_true", default=False,
                        help="Save sample images")
    parser.add_argument("--frames", type=int, default=30,
                        help="Frames per setting")
    args = parser.parse_args()

    print("=" * 60)
    print(" Exposure & Gain Sweep")
    print(f" {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"Device: {args.device}")
    print(f"Mode:   {args.width}x{args.height} {args.fourcc} {args.fps}fps")
    print()

    # Discover controls
    print("Discovering camera controls...")
    controls = get_camera_controls(args.device)
    print(f"Found {len(controls)} controls")

    # Identify exposure and gain control names
    exposure_names = ['exposure_absolute', 'exposure_time_absolute',
                      'exposure', 'auto_exposure', 'exposure_auto']
    gain_names = ['gain', 'analogue_gain', 'digital_gain']

    exp_ctrl = None
    for name in exposure_names:
        if name in controls:
            exp_ctrl = name
            break

    gain_ctrl = None
    for name in gain_names:
        if name in controls:
            gain_ctrl = name
            break

    if exp_ctrl:
        print(f"  Exposure control: {exp_ctrl} (min={controls[exp_ctrl]['min']}, max={controls[exp_ctrl]['max']})")
    else:
        print("  [WARNING] No exposure control found")

    if gain_ctrl:
        print(f"  Gain control: {gain_ctrl} (min={controls[gain_ctrl]['min']}, max={controls[gain_ctrl]['max']})")
    else:
        print("  [WARNING] No gain control found")

    # Print all controls for reference
    print("\nAll controls:")
    for name, info in sorted(controls.items()):
        print(f"  {name}: min={info['min']} max={info['max']}")

    # Build sweep lists
    if args.exposure_list:
        exposures = [int(x.strip()) for x in args.exposure_list.split(",")]
    elif exp_ctrl:
        lo, hi = controls[exp_ctrl]['min'], controls[exp_ctrl]['max']
        # Generate a reasonable sweep
        if hi > 1000:
            exposures = [lo, lo + (hi - lo) // 8, lo + (hi - lo) // 4,
                         lo + (hi - lo) // 2, hi]
        else:
            step = max(1, (hi - lo) // 6)
            exposures = list(range(lo, hi + 1, step))[:8]
    else:
        exposures = [0]

    if args.gain_list:
        gains = [int(x.strip()) for x in args.gain_list.split(",")]
    elif gain_ctrl:
        lo, hi = controls[gain_ctrl]['min'], controls[gain_ctrl]['max']
        step = max(1, (hi - lo) // 5)
        gains = list(range(lo, hi + 1, step))[:6]
    else:
        gains = [0]

    print(f"\nSweep: exposure={exposures}")
    print(f"Sweep: gain={gains}")
    total = len(exposures) * len(gains)
    print(f"Total combinations: {total}")
    print()

    # Save dir
    save_dir = ""
    if args.save:
        save_dir = os.path.expanduser("~/q6a_vision_setup/logs/exposure_gain_samples")
        os.makedirs(save_dir, exist_ok=True)

    csv_path = os.path.expanduser("~/q6a_vision_setup/logs/exposure_gain_sweep.csv")
    results = []
    best_sharpness = 0
    best_combo = ""

    # Disable auto exposure first
    if exp_ctrl:
        # Try to set auto_exposure to manual (usually 1)
        set_v4l2_ctrl(args.device, 'exposure_auto', 1)
        time.sleep(0.2)

    idx = 0
    for exp_val in exposures:
        for gain_val in gains:
            idx += 1
            # Set controls
            if exp_ctrl:
                set_v4l2_ctrl(args.device, exp_ctrl, exp_val)
            if gain_ctrl:
                set_v4l2_ctrl(args.device, gain_ctrl, gain_val)
            time.sleep(0.5)  # Let settings settle

            # Capture and analyze
            stats = capture_and_analyze(
                args.device, args.width, args.height,
                args.fourcc, args.fps, args.frames)

            if stats is None:
                print(f"  [{idx}/{total}] exp={exp_val} gain={gain_val} -> FAILED")
                continue

            sharp = stats['sharpness']
            bright = stats['brightness']
            print(f"  [{idx}/{total}] exp={exp_val:>5} gain={gain_val:>3} -> "
                  f"sharp={sharp:8.1f} bright={bright:6.1f}", end="")

            if sharp > best_sharpness:
                best_sharpness = sharp
                best_combo = f"exp={exp_val} gain={gain_val}"
                print(" <<<")
            else:
                print()

            # Save sample
            sample_path = ""
            if save_dir and stats['frame'] is not None:
                fname = f"exp{exp_val:05d}_gain{gain_val:03d}.jpg"
                sample_path = os.path.join(save_dir, fname)
                cv2.imwrite(sample_path, stats['frame'])

            results.append({
                'timestamp': datetime.now().isoformat(),
                'device': args.device,
                'exposure': exp_val,
                'gain': gain_val,
                'sharpness': round(sharp, 1),
                'brightness': round(bright, 1),
                'brightness_std': round(stats['brightness_std'], 1),
                'sample_path': sample_path,
            })

    # Save CSV
    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[OK] CSV saved: {csv_path}")

    # Summary
    if results:
        ranked = sorted(results, key=lambda r: r['sharpness'], reverse=True)
        print("\n" + "=" * 60)
        print(" TOP 5 SHARPEST SETTINGS")
        print("=" * 60)
        for i, r in enumerate(ranked[:5]):
            print(f"  {i+1}. exp={r['exposure']:>5} gain={r['gain']:>3} "
                  f"sharp={r['sharpness']:8.1f} bright={r['brightness']:6.1f}")
        print(f"\n[INFO] Best: {best_combo} (sharpness={best_sharpness:.1f})")
        if save_dir:
            print(f"[INFO] Samples in: {save_dir}")

    # Restore auto exposure
    if exp_ctrl:
        set_v4l2_ctrl(args.device, 'exposure_auto', 3)  # 3=aperture priority
        print("[INFO] Restored auto exposure")

    print("\nDone.")


if __name__ == "__main__":
    main()
