#!/usr/bin/env python3
"""
Generate a synthetic yellow block test image.

Creates an image with a yellow rectangle on a configurable background,
with optional blur, noise, and brightness variations.

Usage:
    python3 generate_yellow_block_test.py
    python3 generate_yellow_block_test.py --bg light --blur --noise
    python3 generate_yellow_block_test.py --box-x 500 --box-y 250 --box-w 200 --box-h 150
"""

import argparse
import json
import os

import cv2
import numpy as np


def generate_yellow_block(width=1280, height=720,
                          box_x=500, box_y=250,
                          box_w=200, box_h=150,
                          bg='dark', blur=False, noise=False,
                          brightness=1.0):
    """Generate synthetic yellow block test image.

    Returns:
        (bgr_image, metadata_dict)
    """
    # Background
    if bg == 'light':
        img = np.ones((height, width, 3), dtype=np.uint8) * 220
    else:
        img = np.zeros((height, width, 3), dtype=np.uint8)

    # Yellow block (BGR: 0, 255, 255)
    yellow_bgr = (0, 255, 255)
    x1 = max(0, box_x)
    y1 = max(0, box_y)
    x2 = min(width, box_x + box_w)
    y2 = min(height, box_y + box_h)
    cv2.rectangle(img, (x1, y1), (x2, y2), yellow_bgr, -1)

    # Optional brightness adjustment
    if brightness != 1.0:
        img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

    # Optional blur
    if blur:
        ksize = 5
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)

    # Optional noise
    if noise:
        noise_level = 20
        noise_arr = np.random.normal(0, noise_level, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise_arr, 0, 255).astype(np.uint8)

    # Metadata
    meta = {
        'width': width,
        'height': height,
        'expected_bbox': [x1, y1, x2, y2],
        'expected_center': [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        'expected_area': (x2 - x1) * (y2 - y1),
        'bg': bg,
        'blur': blur,
        'noise': noise,
        'brightness': brightness,
    }

    return img, meta


def main():
    parser = argparse.ArgumentParser(description="Generate yellow block test image")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--box-x", type=int, default=500,
                        help="Yellow block top-left X")
    parser.add_argument("--box-y", type=int, default=250,
                        help="Yellow block top-left Y")
    parser.add_argument("--box-w", type=int, default=200,
                        help="Yellow block width")
    parser.add_argument("--box-h", type=int, default=150,
                        help="Yellow block height")
    parser.add_argument("--bg", default="dark", choices=["dark", "light"],
                        help="Background type")
    parser.add_argument("--blur", action="store_true",
                        help="Apply Gaussian blur")
    parser.add_argument("--noise", action="store_true",
                        help="Add Gaussian noise")
    parser.add_argument("--brightness", type=float, default=1.0,
                        help="Brightness multiplier")
    parser.add_argument("--out", default=os.path.expanduser(
        "~/q6a_vision_setup/test_images/yellow_block_synth.png"),
        help="Output image path")
    args = parser.parse_args()

    img, meta = generate_yellow_block(
        width=args.width, height=args.height,
        box_x=args.box_x, box_y=args.box_y,
        box_w=args.box_w, box_h=args.box_h,
        bg=args.bg, blur=args.blur, noise=args.noise,
        brightness=args.brightness)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, img)
    print(f"[OK] Image saved: {args.out} ({args.width}x{args.height})")

    # Save metadata
    meta_path = args.out.rsplit('.', 1)[0] + '.json'
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"[OK] Metadata saved: {meta_path}")

    print(f"  Yellow block: ({args.box_x}, {args.box_y}) -> "
          f"({args.box_x + args.box_w}, {args.box_y + args.box_h})")
    print(f"  Expected center: ({meta['expected_center'][0]:.1f}, "
          f"{meta['expected_center'][1]:.1f})")
    print(f"  Expected area: {meta['expected_area']}")
    print(f"  Background: {args.bg}, blur={args.blur}, noise={args.noise}")


if __name__ == "__main__":
    main()
