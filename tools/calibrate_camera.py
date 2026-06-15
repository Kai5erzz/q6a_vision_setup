#!/usr/bin/env python3
"""
Camera Calibration Script for Q6A Vision Setup.
Uses OpenCV chessboard calibration.
"""

import argparse
import sys
import os
import glob
import cv2
import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser(description="Camera Calibration")
    parser.add_argument("--input-dir", default="~/q6a_vision_setup/calib_images", help="Input image directory")
    parser.add_argument("--cols", type=int, default=9, help="Chessboard inner corners - columns (default: 9)")
    parser.add_argument("--rows", type=int, default=6, help="Chessboard inner corners - rows (default: 6)")
    parser.add_argument("--square-size", type=float, default=25.0, help="Square size in mm (default: 25.0)")
    parser.add_argument("--output", default="~/q6a_vision_setup/logs/camera_calib.yaml", help="Output YAML file")
    args = parser.parse_args()

    input_dir = os.path.expanduser(args.input_dir)
    output_path = os.path.expanduser(args.output)

    # Find images
    images = sorted(glob.glob(os.path.join(input_dir, "*.jpg")))
    if not images:
        print(f"[ERROR] No .jpg images found in {input_dir}")
        print(f"[ERROR] Run capture_calib_images.py first.")
        sys.exit(1)

    print(f"[INFO] Found {len(images)} calibration images")
    print(f"[INFO] Chessboard: {args.cols}x{args.rows} inner corners")
    print(f"[INFO] Square size: {args.square_size} mm")

    # Chessboard pattern
    pattern_size = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_size

    obj_points = []  # 3D points
    img_points = []  # 2D points

    img_size = None
    success_count = 0

    for fname in images:
        img = cv2.imread(fname)
        if img is None:
            print(f"[WARNING] Cannot read: {fname}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if img_size is None:
            img_size = gray.shape[::-1]  # (width, height)

        # Find chessboard corners
        ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        if ret:
            # Refine corners
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            
            obj_points.append(objp)
            img_points.append(corners_refined)
            success_count += 1
            print(f"[OK] {os.path.basename(fname)} - corners found")
        else:
            print(f"[SKIP] {os.path.basename(fname)} - no corners detected")

    if success_count < 3:
        print(f"\n[ERROR] Only {success_count} valid images found. Need at least 3.")
        print("[ERROR] Capture more images with clear chessboard view.")
        sys.exit(1)

    print(f"\n[INFO] Calibrating with {success_count} images...")

    # Calibrate
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None)

    print(f"[OK] Calibration complete")
    print(f"[OK] Reprojection error: {ret:.4f} pixels")

    # Print results
    print(f"\nCamera Matrix:")
    print(camera_matrix)
    print(f"\nDistortion Coefficients:")
    print(dist_coeffs)

    # Save to YAML
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    calib_data = {
        'camera_matrix': {
            'rows': 3,
            'cols': 3,
            'data': camera_matrix.flatten().tolist()
        },
        'distortion_coefficients': {
            'rows': 1,
            'cols': len(dist_coeffs.flatten()),
            'data': dist_coeffs.flatten().tolist()
        },
        'image_width': img_size[0],
        'image_height': img_size[1],
        'reprojection_error': float(ret),
        'num_images': success_count,
        'square_size_mm': args.square_size
    }

    with open(output_path, 'w') as f:
        yaml.dump(calib_data, f, default_flow_style=False)

    print(f"\n[OK] Calibration saved to: {output_path}")


if __name__ == "__main__":
    main()
