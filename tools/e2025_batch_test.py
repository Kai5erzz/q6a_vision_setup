#!/usr/bin/env python3
"""
E2025 Batch Test - run E2025Detector on a directory of real images.

Usage:
    python3 e2025_batch_test.py --input-dir dataset/e2025_real/
    python3 e2025_batch_test.py --input-dir dataset/e2025_real/ --out-dir logs/e2025_real_batch/
"""

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup/vision_app"))
from e2025_detector import E2025Detector


def convert_value(v):
    """Convert numpy types for JSON."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def deep_convert(d):
    if isinstance(d, dict):
        return {k: deep_convert(v) for k, v in d.items()}
    if isinstance(d, list):
        return [deep_convert(v) for v in d]
    return convert_value(d)


def main():
    parser = argparse.ArgumentParser(description="E2025 Batch Test")
    parser.add_argument("--input-dir", required=True, help="Directory with test images")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--black-threshold", type=int, default=80)
    parser.add_argument("--roi-shrink", type=float, default=0.03)
    parser.add_argument("--fast-mode", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.expanduser("~/q6a_vision_setup/logs/e2025_real_batch")
    os.makedirs(out_dir, exist_ok=True)

    # Collect images
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = sorted([
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir)
        if os.path.splitext(f)[1].lower() in exts
    ])

    if not images:
        print(f"[ERROR] No images found in {args.input_dir}")
        sys.exit(1)

    print(f"[INPUT]  {args.input_dir} ({len(images)} images)")
    print(f"[OUTPUT] {out_dir}")
    print()

    det = E2025Detector(
        black_threshold=args.black_threshold,
        roi_shrink=args.roi_shrink,
        fast_mode=args.fast_mode,
    )

    csv_path = os.path.join(out_dir, "summary.csv")
    rows = []

    counts = {'OK': 0, 'NO_LASER': 0, 'LOST': 0}
    black_ok = 0
    rings_ok = 0
    laser_ok = 0
    total_ms = 0
    laser_ms_sum = 0

    for img_path in images:
        fname = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None:
            print(f"  {fname}: [SKIP] cannot read")
            continue

        result = det.detect(img)

        # Save overlay
        overlay = det.draw_overlay(img, result)
        case_name = os.path.splitext(fname)[0]
        case_dir = os.path.join(out_dir, case_name)
        os.makedirs(case_dir, exist_ok=True)
        cv2.imwrite(os.path.join(case_dir, "overlay.jpg"), overlay)

        # Save masks
        for key in ('black_mask', 'red_mask', 'laser_mask'):
            mask = result.get(key)
            if mask is not None:
                cv2.imwrite(os.path.join(case_dir, f"{key}.jpg"), mask)

        # Save JSON
        result_out = {k: v for k, v in result.items()
                      if not (k.endswith('_mask') and isinstance(v, np.ndarray))}
        with open(os.path.join(case_dir, "result.json"), "w") as f:
            json.dump(deep_convert(result_out), f, indent=2)

        # Collect stats
        status = result.get('status', 'LOST')
        counts[status] = counts.get(status, 0) + 1
        if result.get('black_frame', {}).get('found'):
            black_ok += 1
        if result.get('red_rings', {}).get('found'):
            rings_ok += 1
        if result.get('laser_dot', {}).get('found'):
            laser_ok += 1

        timing = result.get('timing', {})
        t_ms = timing.get('total_ms', result.get('detect_ms', 0))
        l_ms = timing.get('laser_dot_ms', 0)
        total_ms += t_ms
        laser_ms_sum += l_ms

        rows.append({
            'filename': fname,
            'status': status,
            'black_found': result.get('black_frame', {}).get('found', False),
            'red_rings_found': result.get('red_rings', {}).get('found', False),
            'center_dot_found': result.get('center_dot', {}).get('found', False),
            'laser_found': result.get('laser_dot', {}).get('found', False),
            'err_x': result.get('err_x', 0),
            'err_y': result.get('err_y', 0),
            'preprocess_ms': timing.get('preprocess_ms', 0),
            'black_frame_ms': timing.get('black_frame_ms', 0),
            'red_rings_ms': timing.get('red_rings_ms', 0),
            'center_dot_ms': timing.get('center_dot_ms', 0),
            'laser_dot_ms': timing.get('laser_dot_ms', 0),
            'total_ms': round(t_ms, 1),
        })

        print(f"  {fname}: {status}  total={t_ms:.1f}ms laser={l_ms:.1f}ms")

    # Write CSV
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    n = len(rows)
    print()
    print("=" * 50)
    print(" B2025 Batch Test Summary")
    print("=" * 50)
    print(f"  Total images:     {n}")
    print(f"  OK:               {counts.get('OK', 0)}")
    print(f"  NO_LASER:         {counts.get('NO_LASER', 0)}")
    print(f"  LOST:             {counts.get('LOST', 0)}")
    if n > 0:
        print(f"  Black found rate: {black_ok}/{n} ({100*black_ok/n:.1f}%)")
        print(f"  Rings found rate: {rings_ok}/{n} ({100*rings_ok/n:.1f}%)")
        print(f"  Laser found rate: {laser_ok}/{n} ({100*laser_ok/n:.1f}%)")
        print(f"  Avg total_ms:     {total_ms/n:.1f}")
        print(f"  Avg laser_dot_ms: {laser_ms_sum/n:.1f}")
    print(f"  CSV: {csv_path}")
    print()


if __name__ == "__main__":
    main()
