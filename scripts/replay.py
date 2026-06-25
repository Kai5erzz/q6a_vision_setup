#!/usr/bin/env python3
"""CLI: Replay a recorded session with optional detection.

Usage:
    # Quick replay with yellow block detector:
    python3 scripts/replay.py --input ./recording_001 --detector yellow_block

    # Realtime replay with web preview:
    python3 scripts/replay.py --input ./recording_001 --mode realtime --web

    # Batch regression, output results to JSON:
    python3 scripts/replay.py --input ./recording_001 --detector yolo_trt \
        --engine ~/models/yolov8n.engine --output-json results.json
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from vision_framework.record.replay_source import ReplaySource


def main():
    parser = argparse.ArgumentParser(
        description="Replay a recorded vision session")
    parser.add_argument("--input", "-i", required=True,
                        help="Session directory to replay")
    parser.add_argument("--mode", choices=["asap", "realtime"], default="asap",
                        help="Replay timing mode")
    parser.add_argument("--loop", action="store_true",
                        help="Loop playback")
    parser.add_argument("--detector", default=None,
                        choices=["yellow_block", "e2025_target", "yolo_trt"],
                        help="Detector to run on replayed frames")
    parser.add_argument("--engine", default=None,
                        help="TensorRT engine path (for yolo_trt)")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--output-json", default=None,
                        help="Write per-frame results to JSON file")
    parser.add_argument("--web", action="store_true",
                        help="Start web preview (needs Flask)")
    parser.add_argument("--web-port", type=int, default=8094)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Max frames to replay (0 = all)")
    args = parser.parse_args()

    # Load replay source
    source = ReplaySource(args.input, mode=args.mode, loop=args.loop)
    print(f"[REPLAY] {args.input}: {source.total_frames} frames, "
          f"{source.resolution[0]}x{source.resolution[1]}, mode={args.mode}")

    # Detector
    detector = None
    if args.detector == "yellow_block":
        from vision_framework.detection import YellowBlockDetector
        detector = YellowBlockDetector()
    elif args.detector == "e2025_target":
        from vision_framework.detection import E2025TargetDetector
        detector = E2025TargetDetector()
    elif args.detector == "yolo_trt":
        if not args.engine:
            print("[ERROR] --engine required for yolo_trt")
            sys.exit(1)
        from vision_framework.detection import TrtYoloDetector
        detector = TrtYoloDetector(
            engine_path=args.engine, conf=args.conf, iou=args.iou)

    # Optional web
    stream = None
    if args.web:
        from vision_framework.web import MjpegStream, create_dashboard_app
        import threading
        stream = MjpegStream(quality=80, max_fps=30.0)
        app = create_dashboard_app(stream, title="Replay Preview")
        threading.Thread(
            target=lambda: app.run(host="0.0.0.0", port=args.web_port,
                                   threaded=True, debug=False, use_reloader=False),
            daemon=True,
        ).start()
        print(f"[REPLAY] Web preview: http://0.0.0.0:{args.web_port}")

    # Replay loop
    results = []
    frame_idx = 0
    start_time = time.monotonic()
    from vision_framework.utils.draw import draw_detection
    draw_fn = draw_detection

    try:
        while source.isOpened():
            ret, frame = source.read()
            if not ret:
                break
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            result_entry = {"frame_idx": frame_idx}

            if detector:
                result = detector.detect(frame)
                result_entry["ok"] = result.ok
                result_entry["target_x"] = result.target_x
                result_entry["target_y"] = result.target_y
                result_entry["confidence"] = result.confidence
                result_entry["bbox"] = list(result.bbox) if result.bbox else None
                result_entry["infer_ms"] = result.infer_ms
                draw_fn(frame, result, 0.0)

            if stream:
                stream.update_frame(frame)

            results.append(result_entry)
            frame_idx += 1

            if frame_idx % 100 == 0:
                elapsed = time.monotonic() - start_time
                print(f"[REPLAY] {frame_idx} frames, "
                      f"{frame_idx/max(elapsed,0.01):.1f} fps")

    except KeyboardInterrupt:
        print("\n[REPLAY] Interrupted")
    finally:
        source.release()
        if detector:
            detector.close()

    elapsed = time.monotonic() - start_time
    print(f"[REPLAY] Done: {frame_idx} frames in {elapsed:.2f}s "
          f"({frame_idx/max(elapsed,0.01):.1f} fps)")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[REPLAY] Results written to {args.output_json}")


if __name__ == "__main__":
    main()
