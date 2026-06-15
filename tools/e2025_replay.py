#!/usr/bin/env python3
"""
E2025 Replay Tool - Offline testing of E2025Detector on images/video.

Usage:
    python3 e2025_replay.py --input /path/to/images/
    python3 e2025_replay.py --input /path/to/video.mp4
    python3 e2025_replay.py --input /path/to/single_image.jpg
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
from e2025_detector import E2025Detector


def collect_inputs(input_path):
    """Collect image/video files from path."""
    p = Path(input_path)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.mp4', '.avi', '.mkv', '.mov'}
        files = sorted([str(f) for f in p.iterdir() if f.suffix.lower() in exts])
        return files
    return []


def process_image(detector, img_path, frame_id, out_dir, args):
    """Process a single image."""
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"  [WARN] Cannot read: {img_path}")
        return None

    result = detector.detect(frame)

    # Save overlay
    if args.save_overlay:
        vis = detector.draw_overlay(frame, result)
        base = Path(img_path).stem
        out_path = os.path.join(out_dir, f"{base}_overlay.jpg")
        cv2.imwrite(out_path, vis)

    return {
        'frame_id': frame_id,
        'timestamp': datetime.now().isoformat(),
        'source': img_path,
        'status': result['status'],
        'target_x': result['target_center'][0] if result['target_center'] else '',
        'target_y': result['target_center'][1] if result['target_center'] else '',
        'laser_x': result['laser_center'][0] if result['laser_center'] else '',
        'laser_y': result['laser_center'][1] if result['laser_center'] else '',
        'err_x': result['err_x'],
        'err_y': result['err_y'],
        'detect_ms': result['detect_ms'],
        'black_found': result['black_frame']['found'],
        'red_found': result['red_target']['found'],
        'laser_found': result['laser_dot']['found'],
    }


def process_video(detector, video_path, out_dir, args):
    """Process a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARN] Cannot open: {video_path}")
        return []

    results = []
    frame_id = 0
    writer = None

    if args.save_overlay:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        base = Path(video_path).stem
        out_path = os.path.join(out_dir, f"{base}_overlay.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.detect(frame)

        if writer:
            vis = detector.draw_overlay(frame, result)
            writer.write(vis)

        results.append({
            'frame_id': frame_id,
            'timestamp': datetime.now().isoformat(),
            'source': video_path,
            'status': result['status'],
            'target_x': result['target_center'][0] if result['target_center'] else '',
            'target_y': result['target_center'][1] if result['target_center'] else '',
            'laser_x': result['laser_center'][0] if result['laser_center'] else '',
            'laser_y': result['laser_center'][1] if result['laser_center'] else '',
            'err_x': result['err_x'],
            'err_y': result['err_y'],
            'detect_ms': result['detect_ms'],
            'black_found': result['black_frame']['found'],
            'red_found': result['red_target']['found'],
            'laser_found': result['laser_dot']['found'],
        })

        frame_id += 1
        if frame_id % 100 == 0:
            print(f"  Processed {frame_id} frames...")

    cap.release()
    if writer:
        writer.release()

    return results


def main():
    parser = argparse.ArgumentParser(description="E2025 Offline Replay Tool")
    parser.add_argument("--input", required=True, help="Image, video, or directory")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--save-overlay", action="store_true", default=True)
    parser.add_argument("--no-overlay", dest="save_overlay", action="store_false")
    parser.add_argument("--black-threshold", type=int, default=60)
    parser.add_argument("--red-h-min1", type=int, default=0)
    parser.add_argument("--red-h-max1", type=int, default=10)
    parser.add_argument("--red-h-min2", type=int, default=170)
    parser.add_argument("--red-h-max2", type=int, default=180)
    parser.add_argument("--laser-h-min", type=int, default=100)
    parser.add_argument("--laser-h-max", type=int, default=140)
    parser.add_argument("--laser-s-min", type=int, default=50)
    parser.add_argument("--laser-v-min", type=int, default=200)
    parser.add_argument("--laser-min-area", type=int, default=5)
    parser.add_argument("--laser-max-area", type=int, default=500)
    args = parser.parse_args()

    # Output directory
    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = os.path.expanduser("~/q6a_vision_setup/logs/e2025_replay")
    os.makedirs(out_dir, exist_ok=True)

    # Create detector
    detector = E2025Detector(
        black_threshold=args.black_threshold,
        red_h_min1=args.red_h_min1, red_h_max1=args.red_h_max1,
        red_h_min2=args.red_h_min2, red_h_max2=args.red_h_max2,
        laser_h_min=args.laser_h_min, laser_h_max=args.laser_h_max,
        laser_s_min=args.laser_s_min, laser_v_min=args.laser_v_min,
        laser_min_area=args.laser_min_area, laser_max_area=args.laser_max_area,
    )

    # Collect inputs
    files = collect_inputs(args.input)
    if not files:
        print(f"[ERROR] No valid files found in: {args.input}")
        sys.exit(1)

    print(f"[INFO] Found {len(files)} file(s) to process")
    print(f"[INFO] Output: {out_dir}")

    all_results = []
    for fpath in files:
        ext = Path(fpath).suffix.lower()
        print(f"\nProcessing: {fpath}")
        if ext in {'.mp4', '.avi', '.mkv', '.mov'}:
            results = process_video(detector, fpath, out_dir, args)
        else:
            results = []
            r = process_image(detector, fpath, 0, out_dir, args)
            if r:
                results.append(r)
        all_results.extend(results)
        print(f"  -> {len(results)} frames, "
              f"OK={sum(1 for r in results if r['status']=='OK')}, "
              f"LOST={sum(1 for r in results if r['status']=='LOST')}")

    # Save CSV
    csv_path = os.path.join(out_dir, "e2025_results.csv")
    if all_results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[OK] CSV saved: {csv_path}")

    # Statistics
    if all_results:
        total = len(all_results)
        ok_count = sum(1 for r in all_results if r['status'] == 'OK')
        target_lost = sum(1 for r in all_results if not r['red_found'])
        laser_lost = sum(1 for r in all_results if not r['laser_found'])

        valid_errors = [(r['err_x'], r['err_y']) for r in all_results
                        if r['err_x'] != '' and r['err_y'] != '']
        if valid_errors:
            ex = [e[0] for e in valid_errors]
            ey = [e[1] for e in valid_errors]
            err_rms = float(np.sqrt(np.mean(np.array(ex)**2 + np.array(ey)**2)))
        else:
            err_rms = 0.0

        detect_times = [r['detect_ms'] for r in all_results if r['detect_ms'] > 0]
        avg_ms = float(np.mean(detect_times)) if detect_times else 0

        print("\n" + "=" * 60)
        print(" STATISTICS")
        print("=" * 60)
        print(f"Total frames:       {total}")
        print(f"OK rate:            {ok_count}/{total} ({100*ok_count/total:.1f}%)")
        print(f"Target lost:        {target_lost}")
        print(f"Laser lost:         {laser_lost}")
        print(f"Avg detect_ms:      {avg_ms:.1f}")
        print(f"Err RMS (px):       {err_rms:.1f}")
        print("=" * 60)


if __name__ == "__main__":
    main()
