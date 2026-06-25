#!/usr/bin/env python3
"""CLI: Record a live vision session to disk.

Usage:
    python3 scripts/record.py --device /dev/video0 --duration 10 --output ./recording_001

    # With YOLO detection results recorded alongside:
    python3 scripts/record.py --device /dev/video0 --duration 10 \
        --detector yellow_block --output ./recording_002
"""

import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from vision_framework.camera.camera_utils import open_camera
from vision_framework.record.recorder import FrameRecorder


def main():
    parser = argparse.ArgumentParser(
        description="Record a live camera session with optional detection")
    parser.add_argument("--device", default=None, help="Camera device path")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--camera-backend",
                        choices=["v4l2", "opencv", "gstreamer", "gst"],
                        default="v4l2")
    parser.add_argument("--gst-decoder", default="nvv4l2decoder")
    parser.add_argument("--duration", type=float, default=10.0,
                        help="Recording duration in seconds (0 = until Ctrl+C)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output session directory")
    parser.add_argument("--buffer-size", type=int, default=500,
                        help="Ring buffer size (max frames in memory)")
    parser.add_argument("--jpeg-quality", type=int, default=80,
                        help="JPEG quality (10-95)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Max frames to record (0 = unlimited)")
    parser.add_argument("--max-size-mb", type=float, default=0.0,
                        help="Max disk usage in MB (0 = unlimited)")
    parser.add_argument("--detector", default=None,
                        choices=["yellow_block", "e2025_target"],
                        help="Optional detector to run alongside recording")
    args = parser.parse_args()

    # Open camera
    cap, dev, name, w, h, fps = open_camera(
        device=args.device,
        fourcc=args.fourcc,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.camera_backend,
        gst_decoder=args.gst_decoder,
    )
    if cap is None:
        print("[ERROR] Cannot open camera")
        sys.exit(1)

    # Optional detector
    detector = None
    if args.detector == "yellow_block":
        from vision_framework.detection import YellowBlockDetector
        detector = YellowBlockDetector()
    elif args.detector == "e2025_target":
        from vision_framework.detection import E2025TargetDetector
        detector = E2025TargetDetector()

    # Start recorder
    recorder = FrameRecorder(
        session_dir=args.output,
        buffer_size=args.buffer_size,
        jpeg_quality=args.jpeg_quality,
        max_frames=args.max_frames,
        max_size_mb=args.max_size_mb,
    )
    recorder.start()
    print(f"[REC] Recording to {args.output}")
    print(f"[REC] Camera: {dev} {name} {w}x{h}@{fps:.1f}")
    print(f"[REC] Buffer: {args.buffer_size} frames, JPEG quality: {args.jpeg_quality}")

    frame_count = 0
    start_time = time.monotonic()
    stats_interval = 1.0
    next_stats = start_time + stats_interval

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.001)
                continue
            now = time.monotonic()
            frame_count += 1

            # Run detector if requested (best-effort)
            det_dict = None
            if detector:
                result = detector.detect(frame)
                det_dict = {
                    "ok": result.ok,
                    "target_x": result.target_x,
                    "target_y": result.target_y,
                    "confidence": result.confidence,
                    "bbox": list(result.bbox) if result.bbox else None,
                    "infer_ms": result.infer_ms,
                    "extra": result.extra,
                }

            recorder.submit_frame(frame, capture_ts=now, detect_result=det_dict)

            # Periodic stats
            if now >= next_stats:
                elapsed = now - start_time
                rstats = recorder.stats
                print(f"[REC] t={elapsed:.1f}s frames={frame_count} "
                      f"written={rstats['frames_written']} "
                      f"dropped={rstats['frames_dropped']} "
                      f"fps={frame_count/max(elapsed,0.01):.1f}")
                next_stats = now + stats_interval

            # Duration check
            if args.duration > 0 and (now - start_time) >= args.duration:
                break
    except KeyboardInterrupt:
        print("\n[REC] Interrupted")
    finally:
        cap.release()
        final = recorder.stop()
        if detector:
            detector.close()
        elapsed = time.monotonic() - start_time
        print(f"[REC] Done: {elapsed:.1f}s, {final['frames_written']} frames, "
              f"{final['frames_dropped']} dropped, output={args.output}")


if __name__ == "__main__":
    main()
