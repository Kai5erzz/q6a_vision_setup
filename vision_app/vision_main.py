#!/usr/bin/env python3
"""
Q6A Vision Main - Gimbal Target Detection

Real-time vision target detection for the Q6A gimbal system.
Supports placeholder and color-blob detectors, with serial output to STM32.

Serial output format:
  $VT,<seq>,<cx>,<cy>,<err_x>,<err_y>,<conf>,<status>,<checksum>
  checksum = XOR of all bytes between $ and the comma before checksum (hex, 2 chars)

Future extensions:
  - YOLOv8-det via ultralytics
  - QAI AppBuilder NPU inference
  - CAN / UART / UDP output to STM32
"""

import argparse
import glob
import os
import sys
import time

try:
    import cv2
    import numpy as np
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e}")
    print("Activate the venv first: source ~/q6a_vision_setup/venv/bin/activate")
    sys.exit(1)

# Optional serial support
try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

# Shared modules
from detectors import PlaceholderDetector, ColorBlobDetector, create_detector
from camera_utils import auto_detect_camera, fourcc_str as _fourcc_str, _probe_device_name


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def fourcc_str(code):
    """Convert FOURCC int to 4-char string."""
    return _fourcc_str(code)


def calc_checksum(payload: str) -> str:
    """XOR checksum of payload string, returned as 2-char uppercase hex."""
    xor_val = 0
    for ch in payload:
        xor_val ^= ord(ch)
    return f"{xor_val:02X}"


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_detections(frame, detections, actual_w, actual_h,
                    err_x=0, err_y=0, conf=0, status="LOST", fps_val=0):
    """Draw detection overlays on frame."""
    h, w = frame.shape[:2]

    # Centre crosshair (thin white)
    cx_frame, cy_frame = w // 2, h // 2
    cv2.drawMarker(frame, (cx_frame, cy_frame), (255, 255, 255),
                   cv2.MARKER_CROSS, 30, 1)

    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        dcx, dcy = int(det['cx']), int(det['cy'])
        det_conf = det['confidence']

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Target centre
        cv2.drawMarker(frame, (dcx, dcy), (0, 0, 255),
                       cv2.MARKER_CROSS, 20, 2)

    # Info text
    info_lines = [
        f"err_x={err_x:.1f}  err_y={err_y:.1f}",
        f"conf={conf:.3f}  status={status}",
        f"FPS={fps_val:.1f}",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(frame, line, (10, 25 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return frame


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Q6A Vision Target Detection")
    parser.add_argument("--device", default=None,
                        help="Camera device (default: auto-detect)")
    parser.add_argument("--auto-device", action="store_true", default=True,
                        help="Auto-detect camera device (default: enabled)")
    parser.add_argument("--no-auto-device", dest="auto_device",
                        action="store_false",
                        help="Disable auto-detection, require --device")
    parser.add_argument("--width", type=int, default=1280,
                        help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720,
                        help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Target FPS (default: 30)")
    parser.add_argument("--fourcc", default="MJPG",
                        help="Camera pixel format FOURCC (default: MJPG)")
    parser.add_argument("--show", action="store_true",
                        help="Show live preview with detections")
    parser.add_argument("--show-mask", action="store_true",
                        help="Show detection mask in separate window")
    parser.add_argument("--no-camera-display-info", action="store_true",
                        help="Suppress verbose camera parameter printing")

    # Detector options
    parser.add_argument("--detector", default="color",
                        choices=["placeholder", "color", "aruco", "apriltag"],
                        help="Detector type (default: color)")
    parser.add_argument("--h-min", type=int, default=0,
                        help="HSV hue min (default: 0)")
    parser.add_argument("--h-max", type=int, default=10,
                        help="HSV hue max (default: 10)")
    parser.add_argument("--s-min", type=int, default=120,
                        help="HSV saturation min (default: 120)")
    parser.add_argument("--s-max", type=int, default=255,
                        help="HSV saturation max (default: 255)")
    parser.add_argument("--v-min", type=int, default=100,
                        help="HSV value min (default: 100)")
    parser.add_argument("--v-max", type=int, default=255,
                        help="HSV value max (default: 255)")
    parser.add_argument("--min-area", type=int, default=200,
                        help="Minimum contour area in pixels (default: 200)")

    # Resize options (detection runs on resized image)
    parser.add_argument("--resize-width", type=int, default=640,
                        help="Resize width for detection (default: 640)")
    parser.add_argument("--resize-height", type=int, default=360,
                        help="Resize height for detection (default: 360)")

    # Serial output options
    parser.add_argument("--serial", default=None,
                        help="Serial port for VT output, e.g. /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200,
                        help="Serial baud rate (default: 115200)")
    parser.add_argument("--send-rate", type=float, default=30.0,
                        help="Serial send rate in Hz (default: 30)")

    args = parser.parse_args()

    verbose = not args.no_camera_display_info

    # -----------------------------------------------------------------------
    # Camera selection
    # -----------------------------------------------------------------------
    device_path = args.device
    device_name = ""

    if device_path is None and args.auto_device:
        if verbose:
            print("[CAMERA] Auto-detecting camera...")
        device_path, device_name = auto_detect_camera(
            fourcc=args.fourcc, width=args.width, height=args.height,
            fps=args.fps, verbose=verbose)
        if device_path is None:
            print("[ERROR] No camera found. Plug in a USB camera or use --device.")
            sys.exit(1)
        print(f"[CAMERA] selected {device_path}: {device_name}")
    elif device_path is None:
        print("[ERROR] No --device specified and --no-auto-device is set.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Open camera
    # -----------------------------------------------------------------------
    if verbose:
        print(f"[INFO] Opening camera: {device_path}")
    cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {device_path}")
        sys.exit(1)

    # Set FOURCC before resolution
    fourcc_code = cv2.VideoWriter_fourcc(*args.fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    # Read back actual values
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    if verbose:
        print(f"[INFO] Requested FOURCC: {args.fourcc}  Actual: {fourcc_str(actual_fourcc)}")
        print(f"[INFO] Requested: {args.width}x{args.height}@{args.fps}  "
              f"Actual: {actual_w}x{actual_h}@{actual_fps:.1f}")
        print(f"[INFO] Detection resize: {args.resize_width}x{args.resize_height}")

    # -----------------------------------------------------------------------
    # Serial port (warning on failure, don't exit)
    # -----------------------------------------------------------------------
    ser = None
    serial_ok = False
    if args.serial:
        if not HAS_SERIAL:
            print("[WARNING] pyserial not installed, serial output disabled.")
        else:
            try:
                ser = serial.Serial(args.serial, args.baud, timeout=0.1)
                serial_ok = True
                if verbose:
                    print(f"[INFO] Serial: {args.serial} @ {args.baud} baud, "
                          f"send rate: {args.send_rate} Hz")
            except Exception as e:
                print(f"[WARNING] Cannot open serial {args.serial}: {e}")
                print(f"[WARNING] Continuing without serial output (stdout only)")

    # -----------------------------------------------------------------------
    # Detector
    # -----------------------------------------------------------------------
    if args.detector == "color":
        detector = create_detector("color",
            h_min=args.h_min, h_max=args.h_max,
            s_min=args.s_min, s_max=args.s_max,
            v_min=args.v_min, v_max=args.v_max,
            min_area=args.min_area)
    else:
        detector = create_detector("placeholder")

    if verbose:
        print(f"[INFO] Detector: {detector.name}")
        print(f"[INFO] Press 'q' to quit, Ctrl+C to stop")
        print()

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------
    frame_count = 0
    vt_seq = 0
    start_time = time.monotonic()
    last_send_time = 0.0
    send_interval = 1.0 / args.send_rate if args.send_rate > 0 else 0.0

    # Scale factors from resize to original
    scale_x = actual_w / args.resize_width
    scale_y = actual_h / args.resize_height

    # Perf tracking
    perf_window_start = time.monotonic()
    perf_frame_count = 0
    perf_detect_ms_sum = 0.0
    perf_loop_ms_sum = 0.0
    perf_serial_ok_count = 0

    try:
        while True:
            loop_start = time.monotonic()

            ret, frame = cap.read()
            if not ret:
                print(f"[ERROR] Failed to read frame {frame_count}")
                break

            frame_count += 1
            perf_frame_count += 1

            # Resize for detection
            det_frame = cv2.resize(frame, (args.resize_width, args.resize_height))

            # Run detection
            det_t0 = time.monotonic()
            detections_raw = detector.detect(det_frame)
            detect_ms = (time.monotonic() - det_t0) * 1000.0
            perf_detect_ms_sum += detect_ms

            # Process detections
            cx_out, cy_out = actual_w / 2.0, actual_h / 2.0
            err_x_out, err_y_out = 0.0, 0.0
            conf_out = 0.0
            status_out = "LOST"

            mask_to_show = None
            if detections_raw:
                det = detections_raw[0]
                debug_cx = det['cx']
                debug_cy = det['cy']
                cx_out = debug_cx * scale_x
                cy_out = debug_cy * scale_y
                err_x_out = cx_out - actual_w / 2.0
                err_y_out = cy_out - actual_h / 2.0
                conf_out = det['confidence']
                status_out = det.get('status', 'OK')
                if 'mask' in det:
                    mask_to_show = det['mask']

            # Print to stdout
            print(f"VISION_TARGET cx={cx_out:.1f} cy={cy_out:.1f} "
                  f"err_x={err_x_out:.1f} err_y={err_y_out:.1f} "
                  f"conf={conf_out:.3f} status={status_out}")

            # Serial output at configured rate
            now = time.monotonic()
            if ser and (now - last_send_time) >= send_interval:
                payload = (f"VT,{vt_seq},{cx_out:.1f},{cy_out:.1f},"
                           f"{err_x_out:.1f},{err_y_out:.1f},"
                           f"{conf_out:.3f},{status_out}")
                csum = calc_checksum(payload)
                vt_line = f"${payload},{csum}\n"
                try:
                    ser.write(vt_line.encode('ascii'))
                    serial_ok = True
                    perf_serial_ok_count += 1
                except Exception as e:
                    serial_ok = False
                    print(f"[WARNING] Serial write failed: {e}")
                last_send_time = now
                vt_seq = (vt_seq + 1) & 0xFFFF  # 0-65535 wrap

            # Loop timing
            loop_ms = (time.monotonic() - loop_start) * 1000.0
            perf_loop_ms_sum += loop_ms

            # Periodic perf stats (every 1 second)
            perf_elapsed = now - perf_window_start
            if perf_elapsed >= 1.0:
                pfps = perf_frame_count / perf_elapsed
                p_det = perf_detect_ms_sum / perf_frame_count
                p_loop = perf_loop_ms_sum / perf_frame_count
                print(f"[PERF] fps={pfps:.1f} detect_ms={p_det:.1f} "
                      f"loop_ms={p_loop:.1f} serial_ok={serial_ok}")
                perf_window_start = now
                perf_frame_count = 0
                perf_detect_ms_sum = 0.0
                perf_loop_ms_sum = 0.0

            # Show preview (scale detections back to original frame coords)
            if args.show:
                detections_orig = []
                for det in detections_raw:
                    bx1, by1, bx2, by2 = det['bbox']
                    detections_orig.append({
                        'cx': det['cx'] * scale_x,
                        'cy': det['cy'] * scale_y,
                        'confidence': det['confidence'],
                        'bbox': (int(bx1 * scale_x), int(by1 * scale_y),
                                 int(bx2 * scale_x), int(by2 * scale_y)),
                    })
                vis = draw_detections(frame.copy(), detections_orig,
                                      actual_w, actual_h,
                                      err_x_out, err_y_out, conf_out,
                                      status_out,
                                      frame_count / max(now - start_time, 0.001))
                cv2.imshow("Q6A Vision", vis)

            # Show mask
            if args.show_mask and mask_to_show is not None:
                cv2.imshow("Q6A Mask", mask_to_show)

            if args.show or args.show_mask:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[INFO] User quit")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")

    # -----------------------------------------------------------------------
    # Final stats
    # -----------------------------------------------------------------------
    elapsed = time.monotonic() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    print(f"\n=== Vision Stats ===")
    print(f"Frames:  {frame_count}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Avg FPS: {fps:.1f}")
    print(f"Detector: {detector.name}")

    cap.release()
    if ser:
        ser.close()
        print(f"[INFO] Serial {args.serial} closed")
    if args.show or args.show_mask:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
