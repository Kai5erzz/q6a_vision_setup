#!/usr/bin/env python3
"""
Generate ArUco Marker Images.
"""

import argparse
import os
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate ArUco Marker")
    parser.add_argument("--id", type=int, default=0, help="Marker ID (default: 0)")
    parser.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary (default: DICT_4X4_50)")
    parser.add_argument("--size", type=int, default=600, help="Image size in pixels (default: 600)")
    parser.add_argument("--out", default=None, help="Output path (default: ~/q6a_vision_setup/logs/aruco_<id>.png)")
    args = parser.parse_args()

    # Load dictionary
    try:
        aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    except Exception as e:
        print(f"[ERROR] Failed to load dictionary {args.dict}: {e}")
        sys.exit(1)

    # Generate marker
    marker_image = cv2.aruco.generateImageMarker(aruco_dict, args.id, args.size)

    # Add white border
    border = 50
    bordered = np.ones((args.size + 2*border, args.size + 2*border), dtype=np.uint8) * 255
    bordered[border:border+args.size, border:border+args.size] = marker_image

    # Save
    if args.out is None:
        out_path = os.path.expanduser(f"~/q6a_vision_setup/logs/aruco_{args.id}.png")
    else:
        out_path = args.out

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, bordered)
    print(f"[OK] Generated ArUco marker ID={args.id} ({args.dict})")
    print(f"[OK] Saved to: {out_path}")
    print(f"[OK] Image size: {args.size + 2*border}x{args.size + 2*border} pixels")


if __name__ == "__main__":
    main()
