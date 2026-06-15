#!/usr/bin/env python3
"""
ArUco Marker Detection Test for Q6A Vision Setup.
"""

import argparse
import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import open_camera, fourcc_str


def main():
    parser = argparse.ArgumentParser(description="ArUco Marker Detection Test")
    parser.add_argument("--device", default=None, help="Camera device (default: auto-detect)")
    parser.add_argument("--fourcc", default="MJPG", help="FOURCC format (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary (default: DICT_4X4_50)")
    parser.add_argument("--show", action="store_true", help="Show live preview")
    parser.add_argument("--save", action="store_true", help="Save detection frame")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to process (default: 100)")
    args = parser.parse_args()

    # Open camera
    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
    if cap is None:
        sys.exit(1)

    # Load ArUco dictionary
    try:
        aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
        aruco_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    except Exception as e:
        print(f"[ERROR] ArUco setup failed: {e}")
        cap.release()
        sys.exit(1)

    print(f"[INFO] ArUco dictionary: {args.dict}")
    print(f"[INFO] Processing {args.frames} frames...")

    frame_count = 0
    saved = False

    try:
        while frame_count < args.frames:
            ret, frame = cap.read()
            if not ret:
                print(f"[ERROR] Failed to read frame {frame_count}")
                break

            frame_count += 1

            # Detect markers
            corners, ids, rejected = detector.detectMarkers(frame)

            if ids is not None and len(ids) > 0:
                for i, (marker_corners, marker_id) in enumerate(zip(corners, ids)):
                    corners_2d = marker_corners.reshape(-1, 2)
                    cx = np.mean(corners_2d[:, 0])
                    cy = np.mean(corners_2d[:, 1])
                    print(f"ARUCO id={marker_id[0]} cx={cx:.1f} cy={cy:.1f} corners={corners_2d.tolist()}")

                # Draw markers on frame
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            if args.show:
                cv2.imshow("ArUco Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[INFO] User quit")
                    break

            if args.save and not saved and ids is not None and len(ids) > 0:
                save_path = os.path.expanduser("~/q6a_vision_setup/logs/aruco_detect.jpg")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                cv2.imwrite(save_path, frame)
                print(f"[INFO] Saved detection frame to: {save_path}")
                saved = True

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")

    print(f"\n[DONE] Processed {frame_count} frames")
    cap.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
