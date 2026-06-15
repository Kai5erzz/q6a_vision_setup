#!/usr/bin/env python3
"""
OpenCV Verification Script for Q6A Vision Setup
Tests OpenCV installation by creating a test image.
"""

import sys
import os

try:
    import cv2
    import numpy as np
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    print("[HINT] Run: pip install opencv-python numpy")
    sys.exit(1)


def main():
    print(f"OpenCV version: {cv2.__version__}")
    print(f"NumPy version:  {np.__version__}")
    print(f"Build info:")
    print(f"  - OpenCV built with: {cv2.getBuildInformation().split(chr(10))[0]}")

    # Create a test image
    width, height = 640, 480
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Fill background with dark blue
    img[:] = (80, 40, 20)

    # Draw a rectangle
    cv2.rectangle(img, (50, 50), (300, 200), (0, 255, 0), 2)

    # Draw a circle
    cv2.circle(img, (450, 240), 100, (0, 0, 255), 3)

    # Draw text
    cv2.putText(img, "Q6A OpenCV OK", (120, 400),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    # Draw a line
    cv2.line(img, (0, 0), (width, height), (255, 255, 0), 1)

    # Save
    save_path = os.path.expanduser("~/q6a_vision_setup/logs/opencv_test.jpg")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    success = cv2.imwrite(save_path, img)

    if success:
        print(f"[OK] Test image saved to: {save_path}")
        print(f"     Image size: {img.shape[1]}x{img.shape[0]}, dtype={img.dtype}")
    else:
        print(f"[ERROR] Failed to save test image to: {save_path}")
        sys.exit(1)

    print("\n[DONE] OpenCV check passed.")


if __name__ == "__main__":
    main()
