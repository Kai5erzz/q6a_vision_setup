#!/usr/bin/env python3
import os
import sys

try:
    import cv2
    import numpy as np
except ImportError as exc:
    print(f"[ERROR] import failed: {exc}")
    print("[HINT] sudo apt install -y python3-opencv python3-numpy")
    sys.exit(1)


def main():
    print(f"OpenCV version: {cv2.__version__}")
    print(f"NumPy version:  {np.__version__}")
    print("Build info:")
    print("  " + cv2.getBuildInformation().splitlines()[0])

    width, height = 640, 480
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (80, 40, 20)
    cv2.rectangle(img, (50, 50), (300, 200), (0, 255, 0), 2)
    cv2.circle(img, (450, 240), 100, (0, 0, 255), 3)
    cv2.line(img, (0, 0), (width, height), (255, 255, 0), 1)
    cv2.putText(img, "Jetson OpenCV OK", (105, 400),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

    save_path = os.path.expanduser("~/jetson_vision_setup/logs/opencv_test.jpg")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if not cv2.imwrite(save_path, img):
        print(f"[ERROR] failed to save: {save_path}")
        return 1
    print(f"[OK] saved test image: {save_path}")
    print("[DONE] OpenCV check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
