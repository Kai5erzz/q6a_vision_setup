#!/usr/bin/env python3
"""
E2025 Target-Only Image Test - run E2025Detector(target_only=True) on a single image.

Saves overlay, masks, and result JSON for debugging.

Usage:
    python3 e2025_target_only_image_test.py --image test_images/e2025_real_debug.jpg
    python3 e2025_target_only_image_test.py --image photo.jpg --out-dir logs/e2025_target_only_test/

If the image doesn't exist, use Web panel's "Save Raw" button to capture one first.
"""

import argparse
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


def run_test(image_path, out_dir, det_params, show=False):
    """Run detector on a single image, save outputs, print results.

    Returns:
        result dict
    """
    os.makedirs(out_dir, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot read: {image_path}")
        print("[INFO]  Use Web panel's 'Save Raw' button to capture a real image first.")
        print("[INFO]  Then copy it to: ~/q6a_vision_setup/test_images/e2025_real_debug.jpg")
        return None

    print(f"Image: {image_path} ({img.shape[1]}x{img.shape[0]})")

    # Force target_only=True
    det_params['target_only'] = True
    det = E2025Detector(**det_params)
    result = det.detect(img)

    # --- Save overlay ---
    overlay = det.draw_overlay(img, result)
    cv2.imwrite(os.path.join(out_dir, "overlay.jpg"), overlay)

    # --- Save masks ---
    for key in ("red_mask", "white_mask", "black_mask"):
        mask = result.get(key)
        if mask is not None:
            cv2.imwrite(os.path.join(out_dir, f"{key}.jpg"), mask)
        else:
            # Try to get mask from detector
            mask_type = key.replace("_mask", "")
            try:
                mask = det.get_mask(img, mask_type)
                cv2.imwrite(os.path.join(out_dir, f"{key}.jpg"), mask)
            except Exception:
                pass

    # --- Save JSON result (strip non-serializable masks) ---
    result_out = {}
    for k, v in result.items():
        if k.endswith("_mask") and isinstance(v, np.ndarray):
            continue
        result_out[k] = v

    result_json = deep_convert(result_out)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result_json, f, indent=2)

    # --- Print summary ---
    print()
    bf = result.get("black_frame", {})
    rr = result.get("red_rings", {})
    cd = result.get("center_dot", {})
    tc = result.get("target_center")

    print(f"  status:          {result.get('status')}")
    print(f"  detect_ms:       {result.get('detect_ms', 0)}")
    print()
    print(f"  frame found:     {bf.get('found')}  method={bf.get('method', 'none')}")
    print(f"  frame center:    {bf.get('center')}")
    print(f"  frame area:      {bf.get('area', 0):.0f}")
    print()
    print(f"  rings found:     {rr.get('found')}  method={rr.get('method', 'none')}")
    print(f"  rings center:    {rr.get('center')}")
    print(f"  rings count:     {len(rr.get('rings', []))}")
    print(f"  mask_area:       {rr.get('mask_area', 0)}")
    print()
    print(f"  center_dot:      {cd.get('found')}  center={cd.get('center')}")
    print(f"  center_dot area: {cd.get('area', 0):.0f}")
    print()
    print(f"  target_center:   {tc}")
    print()

    # --- Timing ---
    timing = result.get("timing", {})
    print(f"  Timing breakdown:")
    print(f"    preprocess:    {timing.get('preprocess_ms', 0):.1f}ms")
    print(f"    border:        {timing.get('border_ms', 0):.1f}ms")
    print(f"    red_rings:     {timing.get('red_rings_ms', 0):.1f}ms")
    print(f"    center_dot:    {timing.get('center_dot_ms', 0):.1f}ms")
    print(f"    total:         {timing.get('total_ms', 0):.1f}ms")
    print()

    # --- Pass/fail judgment ---
    passed = True
    reasons = []

    if not bf.get("found"):
        passed = False
        reasons.append("frame not found")
    if not rr.get("found"):
        passed = False
        reasons.append("rings not found")
    if result.get("status") == "LOST":
        passed = False
        reasons.append("status=LOST")

    result_json["passed"] = passed
    result_json["fail_reasons"] = reasons

    # Final save
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result_json, f, indent=2)

    if passed:
        print("  [PASS]")
    else:
        print(f"  [FAIL] {', '.join(reasons)}")

    print(f"\n  Outputs saved to: {out_dir}")

    if show:
        cv2.imshow("overlay", overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result_json


def main():
    parser = argparse.ArgumentParser(description="E2025 Target-Only Image Test")
    parser.add_argument("--image", default=None,
                        help="Path to test image (default: test_images/e2025_real_debug.jpg)")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: logs/e2025_target_only_test/)")
    parser.add_argument("--black-threshold", type=int, default=80)
    parser.add_argument("--white-v-min", type=int, default=120)
    parser.add_argument("--white-s-max", type=int, default=80)
    parser.add_argument("--roi-shrink", type=float, default=0.03)
    parser.add_argument("--red-s-min", type=int, default=30)
    parser.add_argument("--red-v-min", type=int, default=50)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        image_path = os.path.expanduser("~/q6a_vision_setup/test_images/e2025_real_debug.jpg")
    if not os.path.isfile(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        print()
        print("[INFO] To create a test image:")
        print("  1. Start Web panel: bash ~/q6a_vision_setup/scripts/start_e2025_fast.sh")
        print("  2. Open browser: http://<Q6A-IP>:8092/")
        print("  3. Click 'Save Raw' button in the Web panel")
        print("  4. Copy the saved image to: ~/q6a_vision_setup/test_images/e2025_real_debug.jpg")
        print()
        print("  Or use synthetic image:")
        print("  python3 ~/q6a_vision_setup/tools/generate_e2025_target.py")
        sys.exit(1)

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.expanduser("~/q6a_vision_setup/logs/e2025_target_only_test")

    det_params = {
        "black_threshold": args.black_threshold,
        "white_v_min": args.white_v_min,
        "white_s_max": args.white_s_max,
        "roi_shrink": args.roi_shrink,
        "red_s_min": args.red_s_min,
        "red_v_min": args.red_v_min,
    }

    result = run_test(image_path, out_dir, det_params, show=args.show)
    if result is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
