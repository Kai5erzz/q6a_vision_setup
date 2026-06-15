#!/usr/bin/env python3
"""
AprilTag Detection Test for Q6A Vision Setup.
"""

import argparse
import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_utils import open_camera, fourcc_str

# Try to import apriltag libraries
HAS_PUPIL_APRILTAGS = False
HAS_APRILTAG = False

try:
    import pupil_apriltags
    HAS_PUPIL_APRILTAGS = True
except ImportError:
    pass

if not HAS_PUPIL_APRILTAGS:
    try:
        import apriltag
        HAS_APRILTAG = True
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser(description="AprilTag Detection Test")
    parser.add_argument("--device", default=None, help="Camera device (default: auto-detect)")
    parser.add_argument("--fourcc", default="MJPG", help="FOURCC format (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument("--family", default="tag36h11", help="Tag family (default: tag36h11)")
    parser.add_argument("--show", action="store_true", help="Show live preview")
    parser.add_argument("--save", action="store_true", help="Save detection frame")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames (default: 100)")
    args = parser.parse_args()

    # Check apriltag availability
    if not HAS_PUPIL_APRILTAGS and not HAS_APRILTAG:
        print("[ERROR] No AprilTag library available.")
        print("[ERROR] Install one of:")
        print("  pip install pupil-apriltags")
        print("  pip install apriltag")
        sys.exit(1)

    # Initialize detector
    if HAS_PUPIL_APRILTAGS:
        print(f"[INFO] Using pupil-apriltags")
        detector = pupil_apriltags.Detector(families=args.family)
    else:
        print(f"[INFO] Using apriltag")
        detector = apriltag.Detector(apriltag.DetectorOptions(families=args.family))

    print(f"[INFO] Tag family: {args.family}")

    # Open camera
    cap, dev_path, dev_name, w, h, fps = open_camera(
        device=args.device, fourcc=args.fourcc, width=args.width, height=args.height, fps=args.fps)
    if cap is None:
        sys.exit(1)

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

            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect
            if HAS_PUPIL_APRILTAGS:
                results = detector.detect(gray)
            else:
                results = detector.detect(gray)

            if results:
                for r in results:
                    cx = r.center[0]
                    cy = r.center[1]
                    margin = r.decision_margin if hasattr(r, 'decision_margin') else 0
                    print(f"APRILTAG id={r.tag_id} cx={cx:.1f} cy={cy:.1f} margin={margin:.2f}")

                    # Draw detection
                    pts = r.corners.astype(int)
                    cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{r.tag_id}", (int(cx), int(cy)-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if args.show:
                cv2.imshow("AprilTag Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[INFO] User quit")
                    break

            if args.save and not saved and results:
                save_path = os.path.expanduser("~/q6a_vision_setup/logs/apriltag_detect.jpg")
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
