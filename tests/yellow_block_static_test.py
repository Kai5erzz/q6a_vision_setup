#!/usr/bin/env python3
"""
Yellow Block Static Image Test - run YellowBlockDetector on a single image.

Usage:
    python3 yellow_block_static_test.py --image test_images/yellow_block_synth.png
    python3 yellow_block_static_test.py --image photo.jpg --out-dir logs/yellow_block_static_test/
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup/vision_app"))
from detectors import YellowBlockDetector, draw_yellow_overlay


def run_test(image_path, out_dir, det_params=None, show=False):
    """Run detector on a single image, save outputs, print results.

    Returns:
        result dict
    """
    os.makedirs(out_dir, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot read: {image_path}")
        print("  Hint: capture a yellow block photo via Web snapshot or phone camera,")
        print(f"  and save it to: {image_path}")
        return None

    print(f"Image: {image_path} ({img.shape[1]}x{img.shape[0]})")

    params = det_params or {}
    det = YellowBlockDetector(**params)

    # Run detection
    detections = det.detect(img)
    result = detections[0] if detections else {'status': 'LOST'}

    # Save overlay
    overlay = draw_yellow_overlay(img, result)
    cv2.imwrite(os.path.join(out_dir, "overlay.jpg"), overlay)

    # Save mask
    mask = det.get_mask()
    if mask is not None:
        cv2.imwrite(os.path.join(out_dir, "mask.jpg"), mask)

    # Save JSON result
    result_out = {}
    for k, v in result.items():
        if isinstance(v, np.ndarray):
            continue
        result_out[k] = v

    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    def deep_convert(d):
        if isinstance(d, dict):
            return {k: deep_convert(v) for k, v in d.items()}
        if isinstance(d, list):
            return [deep_convert(v) for v in d]
        return convert(d)

    result_json = deep_convert(result_out)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result_json, f, indent=2)

    # Print summary
    print(f"\n--- Detection Result ---")
    print(f"  status    : {result.get('status', 'N/A')}")
    print(f"  cx/cy     : {result.get('cx', 0):.1f} / {result.get('cy', 0):.1f}")
    print(f"  err_x/y   : {result.get('err_x', 0):.1f} / {result.get('err_y', 0):.1f}")
    print(f"  bbox      : {result.get('bbox', [0, 0, 0, 0])}")
    print(f"  area      : {result.get('area', 0):.1f}")
    print(f"  confidence: {result.get('confidence', 0):.3f}")
    print(f"  detect_ms : {result.get('detect_ms', 0):.2f}")
    print(f"\nOutputs saved to: {out_dir}")

    if show:
        cv2.imshow("Yellow Block Overlay", overlay)
        if mask is not None:
            cv2.imshow("Mask", mask)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result


def main():
    parser = argparse.ArgumentParser(description="Yellow block static image test")
    parser.add_argument("--image", default=os.path.expanduser(
        "~/q6a_vision_setup/test_images/yellow_block_test.jpg"),
        help="Input image path")
    parser.add_argument("--out-dir", default=os.path.expanduser(
        "~/q6a_vision_setup/logs/yellow_block_static_test/"),
        help="Output directory")
    parser.add_argument("--h-min", type=int, default=18)
    parser.add_argument("--h-max", type=int, default=45)
    parser.add_argument("--s-min", type=int, default=60)
    parser.add_argument("--v-min", type=int, default=80)
    parser.add_argument("--min-area", type=int, default=100)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    det_params = {
        'h_min': args.h_min,
        'h_max': args.h_max,
        's_min': args.s_min,
        'v_min': args.v_min,
        'min_area': args.min_area,
    }

    result = run_test(args.image, args.out_dir, det_params, show=args.show)
    if result is None:
        sys.exit(1)

    # Return exit code based on status
    sys.exit(0 if result.get('status') == 'OK' else 1)


if __name__ == "__main__":
    main()
