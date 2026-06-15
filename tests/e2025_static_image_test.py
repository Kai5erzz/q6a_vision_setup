#!/usr/bin/env python3
"""
E2025 Static Image Test - run E2025Detector on a single image and save results.

Usage:
    python3 e2025_static_image_test.py --image test_images/e2025_target_synth.png
    python3 e2025_static_image_test.py --image photo.jpg --out-dir logs/e2025_static_test/
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup/vision_app"))
from e2025_detector import E2025Detector


def run_test(image_path, out_dir, det_params, show=False):
    """Run detector on a single image, save outputs, print results.

    Returns:
        result dict (with detect_ms, status, etc.)
    """
    os.makedirs(out_dir, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot read: {image_path}")
        return None

    print(f"Image: {image_path} ({img.shape[1]}x{img.shape[0]})")

    det = E2025Detector(**det_params)
    result = det.detect(img)

    # --- Save overlay ---
    overlay = det.draw_overlay(img, result)
    cv2.imwrite(os.path.join(out_dir, "overlay.jpg"), overlay)

    # --- Save masks ---
    for key in ("black_mask", "red_mask", "laser_mask"):
        mask = result.get(key)
        if mask is not None:
            cv2.imwrite(os.path.join(out_dir, f"{key}.jpg"), mask)

    # --- Save JSON result (strip non-serializable masks) ---
    result_out = {}
    for k, v in result.items():
        if k.endswith("_mask") and isinstance(v, np.ndarray):
            continue
        result_out[k] = v

    # Convert numpy types for JSON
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

    # --- Print summary ---
    print()
    bf = result.get("black_frame", {})
    rr = result.get("red_rings", {})
    cd = result.get("center_dot", {})
    ld = result.get("laser_dot", {})
    tc = result.get("target_center")
    lc = result.get("laser_center")

    print(f"  status:          {result.get('status')}")
    print(f"  black_frame:     found={bf.get('found')} area={bf.get('area', 0):.0f}")
    print(f"  red_rings:       found={rr.get('found')} method={rr.get('method', 'none')} "
          f"rings={len(rr.get('rings', []))}")
    print(f"  center_dot:      found={cd.get('found')} area={cd.get('area', 0):.0f}")
    print(f"  laser_dot:       found={ld.get('found')} area={ld.get('area', 0):.0f} "
          f"score={ld.get('score', 0):.1f}")
    print(f"  target_center:   {tc}")
    print(f"  laser_center:    {lc}")
    print(f"  err_x:           {result.get('err_x', 0)}")
    print(f"  err_y:           {result.get('err_y', 0)}")
    print(f"  detect_ms:       {result.get('detect_ms', 0)}")

    # --- Compare with metadata if available ---
    meta_path = os.path.splitext(image_path)[0] + ".json"
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

        print()
        print("  --- Comparison with metadata ---")
        exp_tc = meta.get("target_center")
        exp_lc = meta.get("laser_center")

        if exp_tc:
            print(f"  expected target_center: {exp_tc}")
            if tc:
                t_err = np.sqrt((tc[0] - exp_tc[0]) ** 2 + (tc[1] - exp_tc[1]) ** 2)
                print(f"  target_error_px:        {t_err:.1f}")
                result_json["target_error_px"] = round(t_err, 1)

        if exp_lc:
            print(f"  expected laser_center:  {exp_lc}")
            if lc:
                l_err = np.sqrt((lc[0] - exp_lc[0]) ** 2 + (lc[1] - exp_lc[1]) ** 2)
                print(f"  laser_error_px:         {l_err:.1f}")
                result_json["laser_error_px"] = round(l_err, 1)

        exp_ex = meta.get("expected_err_x", 0)
        exp_ey = meta.get("expected_err_y", 0)
        print(f"  expected err:           ({exp_ex}, {exp_ey})")
        act_ex = result.get("err_x", 0)
        act_ey = result.get("err_y", 0)
        err_err = np.sqrt((act_ex - exp_ex) ** 2 + (act_ey - exp_ey) ** 2)
        print(f"  err_error_px:           {err_err:.1f}")
        result_json["err_error_px"] = round(err_err, 1)

        # Re-save with comparison data
        with open(os.path.join(out_dir, "result.json"), "w") as f:
            json.dump(result_json, f, indent=2)

    # --- Pass/fail judgment ---
    print()
    passed = True
    reasons = []

    if not bf.get("found"):
        passed = False
        reasons.append("black_frame not found")
    if not rr.get("found"):
        passed = False
        reasons.append("red_rings not found")

    with_laser = True
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        with_laser = meta.get("with_laser", True)

    if with_laser and not ld.get("found"):
        passed = False
        reasons.append("laser_dot not found (expected)")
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
    parser = argparse.ArgumentParser(description="E2025 Static Image Test")
    parser.add_argument("--image", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--black-threshold", type=int, default=80)
    parser.add_argument("--roi-shrink", type=float, default=0.03)
    parser.add_argument("--red-s-min", type=int, default=50)
    parser.add_argument("--red-v-min", type=int, default=50)
    parser.add_argument("--laser-h-min", type=int, default=115)
    parser.add_argument("--laser-h-max", type=int, default=165)
    parser.add_argument("--laser-s-min", type=int, default=40)
    parser.add_argument("--laser-v-min", type=int, default=80)
    parser.add_argument("--laser-bright-v-min", type=int, default=220)
    parser.add_argument("--laser-min-area", type=int, default=1)
    parser.add_argument("--laser-max-area", type=int, default=500)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        image_path = os.path.expanduser("~/q6a_vision_setup/test_images/e2025_target_synth.png")
    if not os.path.isfile(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        print("[INFO]  Generate one with: python3 tools/generate_e2025_target.py")
        sys.exit(1)

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.expanduser("~/q6a_vision_setup/logs/e2025_static_test")

    det_params = {
        "black_threshold": args.black_threshold,
        "roi_shrink": args.roi_shrink,
        "red_s_min": args.red_s_min,
        "red_v_min": args.red_v_min,
        "laser_h_min": args.laser_h_min,
        "laser_h_max": args.laser_h_max,
        "laser_s_min": args.laser_s_min,
        "laser_v_min": args.laser_v_min,
        "laser_bright_v_min": args.laser_bright_v_min,
        "laser_min_area": args.laser_min_area,
        "laser_max_area": args.laser_max_area,
    }

    result = run_test(image_path, out_dir, det_params, show=args.show)
    if result is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
