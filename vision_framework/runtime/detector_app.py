import os
import struct
import threading
import time

from vision_framework.runtime.vision_loop import VisionLoop
from vision_framework.utils.draw import draw_detection


def run_detector_app(detector, args, app_title="Q6A Vision",
                     draw_fn=None, serial_payload="target"):
    """Run a DetectorBase instance with high-speed camera, web and serial.

    Args:
        detector: DetectorBase implementation.
        args: argparse namespace with common camera/web/serial fields.
        app_title: Web UI title.
        draw_fn: Optional `(frame, result, fps) -> frame` overlay function.
        serial_payload:
            - "target": msg_id, target_x, target_y, confidence
            - "error": msg_id, err_x, err_y, confidence
    """
    draw_fn = draw_fn or draw_detection

    serial_link = None
    if getattr(args, "serial_port", None):
        from vision_framework.comm import SerialLink
        serial_link = SerialLink(args.serial_port, int(args.baud))
        serial_link.open()
        print(f"[SERIAL] opened {args.serial_port} @ {args.baud}")

    # Recording setup
    recorder = None
    if getattr(args, "record", None):
        from vision_framework.record.recorder import FrameRecorder
        recorder = FrameRecorder(args.record)
        recorder.start()

    camera_backend = getattr(args, "camera_backend", None) or getattr(args, "backend", "auto")
    gst_decoder = getattr(args, "gst_decoder", None) or "jpegdec"

    status = {
        "engine": os.path.basename(getattr(args, "engine", "")) or detector.name,
        "camera": {
            "device": args.device or "auto",
            "device_name": "",
            "resolution": f"{args.width}x{args.height}",
            "fourcc": args.fourcc,
            "actual_fps": args.fps,
            "backend": camera_backend,
        },
        "target": {
            "cx": 0.0, "cy": 0.0, "err_x": 0.0, "err_y": 0.0,
            "confidence": 0.0, "status": "LOST",
            "class_name": detector.name, "class_id": -1,
        },
        "perf": {
            "capture_fps": 0.0, "detect_fps": 0.0, "infer_ms": 0.0,
            "stream_fps": 0.0, "jpeg_ms": 0.0, "detection_count": 0,
        },
        "serial": {
            "serial_ok": bool(serial_link),
            "serial_port": args.serial_port or "",
            "send_rate": 0,
            "send_total": 0,
            "send_errors": 0,
            "last_hex": "",
            "last_error": "",
        },
        "preview": {
            "width": 0, "height": 0, "fps": 0, "client_count": 0,
        },
    }

    stream = None
    if not getattr(args, "no_web", False):
        from vision_framework.web import MjpegStream, create_dashboard_app
        stream = MjpegStream(quality=int(args.web_quality))

        def get_status():
            if stream:
                status["preview"]["client_count"] = stream.client_count
                status["perf"]["stream_fps"] = round(float(stream.stream_fps), 1)
                status["perf"]["jpeg_ms"] = round(float(stream.encode_ms), 1)
            return dict(status)

        app = create_dashboard_app(stream, get_status=get_status, title=app_title)
        thread = threading.Thread(
            target=lambda: app.run(
                host=args.web_host,
                port=int(args.web_port),
                threaded=True,
                debug=False,
                use_reloader=False,
            ),
            daemon=True,
        )
        thread.start()
        print(f"[WEB] http://{args.web_host}:{args.web_port}")

    def on_result(frame, result, fps):
        if recorder:
            det_dict = {
                "ok": result.ok, "target_x": result.target_x,
                "target_y": result.target_y, "confidence": result.confidence,
            } if result else None
            recorder.submit_frame(frame, detect_result=det_dict)
        h, w = frame.shape[:2]
        detections = result.extra.get("all_detections", [])
        class_name = result.extra.get("class_name", detector.name)
        status_text = result.extra.get("status", "OK" if result.ok else "LOST")
        status["camera"]["resolution"] = f"{w}x{h}"
        status["perf"].update({
            "capture_fps": round(float(fps), 1),
            "detect_fps": round(float(fps), 1),
            "infer_ms": round(float(result.infer_ms), 1),
            "detection_count": len(detections) if detections else (1 if result.ok else 0),
        })
        status["target"].update({
            "cx": round(float(result.target_x), 1),
            "cy": round(float(result.target_y), 1),
            "err_x": round(float(result.extra.get("err_x", result.target_x - w / 2.0)), 1),
            "err_y": round(float(result.extra.get("err_y", result.target_y - h / 2.0)), 1),
            "confidence": round(float(result.confidence), 4),
            "status": status_text if result.ok else "LOST",
            "class_name": class_name if result.ok else "",
            "class_id": result.extra.get("class_id", -1),
        })
        status["preview"].update({
            "width": w,
            "height": h,
            "fps": round(float(fps), 1),
            "client_count": getattr(stream, "client_count", 0) if stream else 0,
        })

        if serial_link and (result.ok or getattr(args, "serial_send_lost", False)):
            status_ok = bool(result.ok)
            if getattr(args, "serial_packet", "compact") == "target22":
                payload = struct.pack(
                    "<BBfffff",
                    1 if status_ok else 0,
                    0,
                    float(result.target_x),
                    float(result.target_y),
                    float(result.extra.get("err_x", result.target_x - w / 2.0)),
                    float(result.extra.get("err_y", result.target_y - h / 2.0)),
                    float(result.confidence),
                )
            elif serial_payload == "error":
                payload = struct.pack(
                    "<Bfff",
                    0x10,
                    float(result.extra.get("err_x", 0.0)),
                    float(result.extra.get("err_y", 0.0)),
                    float(result.confidence),
                )
            else:
                payload = struct.pack(
                    "<Bfff",
                    0x10,
                    float(result.target_x),
                    float(result.target_y),
                    float(result.confidence),
                )
            now = time.monotonic()
            min_interval = 1.0 / float(args.serial_rate) if float(args.serial_rate or 0) > 0 else 0.0
            last_send = status["serial"].setdefault("_last_send_t", 0.0)
            if min_interval <= 0.0 or now - last_send >= min_interval:
                try:
                    if getattr(args, "serial_format", "framed") == "raw":
                        serial_link.send_raw(payload)
                        sent_hex = payload.hex(" ")
                    else:
                        from vision_framework.comm.protocol import encode_frame
                        frame_bytes = encode_frame(payload)
                        serial_link.send_raw(frame_bytes)
                        sent_hex = frame_bytes.hex(" ")
                    status["serial"]["_last_send_t"] = now
                    status["serial"]["send_total"] += 1
                    status["serial"]["last_hex"] = sent_hex[:160]
                    status["serial"]["last_error"] = ""
                    if getattr(args, "serial_debug", False):
                        print(
                            f"[SERIAL] tx#{status['serial']['send_total']} "
                            f"ok={status_ok} fmt={args.serial_format} "
                            f"packet={args.serial_packet} bytes={len(bytes.fromhex(sent_hex.replace(' ', '')))} "
                            f"hex={sent_hex}",
                            flush=True,
                        )
                except Exception as exc:
                    status["serial"]["send_errors"] += 1
                    status["serial"]["last_error"] = str(exc)
                    print(f"[SERIAL] send failed: {exc}", flush=True)

    def on_frame(frame, result, fps):
        draw_fn(frame, result, fps)
        if stream:
            stream.update_frame(frame)
            status["perf"]["jpeg_ms"] = round(float(stream.encode_ms), 1)

    def on_camera_open(dev, name, w, h, fps):
        status["camera"].update({
            "device": dev or "unknown",
            "device_name": name or "",
            "resolution": f"{w}x{h}",
            "actual_fps": round(float(fps), 1),
            "backend": camera_backend,
        })

    # If replay mode, override camera_device to None and pass replay_dir
    replay_dir = getattr(args, "replay", None)
    replay_mode = getattr(args, "replay_mode", "asap")
    replay_loop = getattr(args, "replay_loop", False)

    loop = VisionLoop(
        detector=detector,
        on_result=on_result,
        on_frame=on_frame,
        on_camera_open=on_camera_open,
        camera_device=args.device,
        camera_width=int(args.width),
        camera_height=int(args.height),
        camera_fps=int(args.fps),
        camera_fourcc=args.fourcc,
        camera_backend=camera_backend,
        gst_decoder=gst_decoder,
        headless=not getattr(args, "show", False),
        replay_dir=replay_dir,
    )
    try:
        loop.run()
    finally:
        if recorder:
            stats = recorder.stop()
            print(f"[REC] session saved: {stats['frames_written']} frames, "
                  f"{stats['frames_dropped']} dropped, dir={stats['session_dir']}")
        if serial_link:
            serial_link.close()


def add_common_app_args(parser, default_width=640, default_height=480,
                        default_fps=400, default_port=8094):
    parser.add_argument("--device", default=None)
    parser.add_argument("--camera-backend",
                        choices=["auto", "v4l2", "opencv", "gstreamer", "gst"],
                        default="auto")
    parser.add_argument("--gst-decoder", choices=["auto", "jpegdec"],
                        default="jpegdec")
    parser.add_argument("--width", type=int, default=default_width)
    parser.add_argument("--height", type=int, default=default_height)
    parser.add_argument("--fps", type=int, default=default_fps)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--no-web", action="store_true")
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=default_port)
    parser.add_argument("--web-quality", type=int, default=80)
    parser.add_argument("--serial-port", default=None)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--serial-format", choices=["framed", "raw"],
                        default="framed",
                        help="framed=A5 5A + len + payload + crc + CRLF; raw=payload only")
    parser.add_argument("--serial-packet", choices=["compact", "target22"],
                        default="compact",
                        help="compact=<msg_id,u8 + 3 float>; target22=<status,target_id + 5 float>")
    parser.add_argument("--serial-rate", type=float, default=0.0,
                        help="max serial send rate; <=0 sends every eligible result")
    parser.add_argument("--serial-send-lost", action="store_true",
                        help="also send packets when target is LOST")
    parser.add_argument("--serial-debug", action="store_true",
                        help="print every transmitted serial packet as hex")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--record", default=None,
                        help="Record session to this directory")
    parser.add_argument("--replay", default=None,
                        help="Replay from this session directory")
    parser.add_argument("--replay-mode", choices=["asap", "realtime"],
                        default="asap")
    parser.add_argument("--replay-loop", action="store_true")
    return parser
