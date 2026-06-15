#!/usr/bin/env python3
"""
Generate a synthetic E2025 target paper image for testing.

Creates a realistic target with:
  - White background
  - Thick black rectangular border
  - Red concentric circle thin lines
  - Red center dot
  - Optional blue-purple laser dot
  - Optional blur, brightness, perspective, noise

Usage:
    python3 generate_e2025_target.py --with-laser --laser-x 540 --laser-y 730
    python3 generate_e2025_target.py --no-laser --blur 2
"""

import argparse
import json
import os

import cv2
import numpy as np


def generate_target(width=1024, height=1400,
                    border_margin=80, border_thickness=45,
                    rings=5, ring_step=55, ring_thickness=3,
                    center_dot_radius=7,
                    with_laser=False, laser_x=None, laser_y=None,
                    laser_radius=6,
                    blur=0, brightness=1.0, noise=0, perspective=0.0):
    """Generate synthetic E2025 target.

    Returns:
        (bgr_image, metadata_dict)
    """
    # White canvas
    img = np.ones((height, width, 3), dtype=np.uint8) * 255

    cx = width // 2
    cy = height // 2

    # --- Black border ---
    bt = border_thickness
    bm = border_margin
    # Outer rect
    cv2.rectangle(img, (bm, bm), (width - bm - 1, height - bm - 1), (0, 0, 0), bt)
    # Fill border solid
    img[bm:bm + bt, :] = 0
    img[height - bm - bt:height - bm, :] = 0
    img[:, bm:bm + bt] = 0
    img[:, width - bm - bt:width - bm] = 0

    # --- Red concentric circles ---
    for i in range(1, rings + 1):
        r = i * ring_step
        cv2.circle(img, (cx, cy), r, (0, 0, 255), ring_thickness)

    # --- Red center dot ---
    cv2.circle(img, (cx, cy), center_dot_radius, (0, 0, 255), -1)

    # --- Laser dot ---
    laser_center = None
    if with_laser:
        lx = laser_x if laser_x is not None else cx + 50
        ly = laser_y if laser_y is not None else cy + 30
        laser_center = [lx, ly]
        # Glow
        for r in range(laser_radius * 4, 0, -1):
            alpha = max(0, 1.0 - r / (laser_radius * 4))
            c = int(255 * alpha)
            cv2.circle(img, (lx, ly), r, (c, 0, c), -1)
        # Core bright purple
        cv2.circle(img, (lx, ly), laser_radius, (255, 100, 255), -1)

    # --- Perspective ---
    if perspective > 0:
        h, w = img.shape[:2]
        src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        s = w * perspective
        dst_pts = np.float32([
            [s, s * 1.5],
            [w - s * 1.5, s],
            [w - s, h - s],
            [s * 1.5, h - s * 1.5],
        ])
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        img = cv2.warpPerspective(img, M, (w, h), borderValue=(245, 245, 245))

    # --- Brightness ---
    if abs(brightness - 1.0) > 0.01:
        img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

    # --- Noise ---
    if noise > 0:
        n = np.random.randint(-noise, noise + 1, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)

    # --- Blur ---
    if blur > 0:
        k = blur * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), 0)

    # Metadata
    target_center = [cx, cy]
    meta = {
        "target_center": target_center,
        "laser_center": laser_center,
        "expected_err_x": round(laser_center[0] - cx, 1) if laser_center else 0,
        "expected_err_y": round(laser_center[1] - cy, 1) if laser_center else 0,
        "image_width": width,
        "image_height": height,
        "with_laser": with_laser,
        "rings": rings,
        "ring_step": ring_step,
        "border_margin": border_margin,
        "border_thickness": border_thickness,
    }

    return img, meta


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic E2025 target")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1400)
    parser.add_argument("--border-margin", type=int, default=80)
    parser.add_argument("--border-thickness", type=int, default=45)
    parser.add_argument("--rings", type=int, default=5)
    parser.add_argument("--ring-step", type=int, default=55)
    parser.add_argument("--ring-thickness", type=int, default=3)
    parser.add_argument("--center-dot-radius", type=int, default=7)
    parser.add_argument("--with-laser", action="store_true", default=True)
    parser.add_argument("--no-laser", dest="with_laser", action="store_false")
    parser.add_argument("--laser-x", type=int, default=540)
    parser.add_argument("--laser-y", type=int, default=730)
    parser.add_argument("--laser-radius", type=int, default=6)
    parser.add_argument("--blur", type=int, default=0)
    parser.add_argument("--brightness", type=float, default=1.0)
    parser.add_argument("--noise", type=int, default=0)
    parser.add_argument("--perspective", type=float, default=0.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = args.out
    if out_path is None:
        out_dir = os.path.expanduser("~/q6a_vision_setup/test_images")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "e2025_target_synth.png")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    img, meta = generate_target(
        width=args.width, height=args.height,
        border_margin=args.border_margin,
        border_thickness=args.border_thickness,
        rings=args.rings, ring_step=args.ring_step,
        ring_thickness=args.ring_thickness,
        center_dot_radius=args.center_dot_radius,
        with_laser=args.with_laser,
        laser_x=args.laser_x, laser_y=args.laser_y,
        laser_radius=args.laser_radius,
        blur=args.blur, brightness=args.brightness,
        noise=args.noise, perspective=args.perspective,
    )

    cv2.imwrite(out_path, img)

    # Save metadata JSON
    json_path = os.path.splitext(out_path)[0] + ".json"
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] Image: {out_path}")
    print(f"[OK] Meta:  {json_path}")
    print(f"  Size: {meta['image_width']}x{meta['image_height']}")
    print(f"  target_center: {meta['target_center']}")
    print(f"  laser_center:  {meta['laser_center']}")
    print(f"  expected_err:  ({meta['expected_err_x']}, {meta['expected_err_y']})")


if __name__ == "__main__":
    main()
