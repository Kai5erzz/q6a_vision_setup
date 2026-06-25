import argparse
import os
import signal
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from vision_framework.camera.camera_utils import open_camera
from vision_framework.utils.draw import draw_detection


@dataclass
class HighSpeedYoloConfig:
    device: Optional[str] = None
    width: int = 1280
    height: int = 720
    fps: int = 200
    fourcc: str = "MJPG"
    camera_backend: str = "auto"
    gst_decoder: str = "jpegdec"
    detect_rate: float = 0.0
    web_host: str = "0.0.0.0"
    web_port: int = 8096
    web_quality: int = 65
    web_fps: float = 15.0
    stream_scale: float = 0.75
    overlay_rate: float = 0.0
    stats_interval: float = 2.0
    no_web: bool = False
    always_overlay: bool = False
    show: bool = False
    title: str = "Q6A YOLO NPU"
    csv_latency: str = ""


def add_highspeed_yolo_args(parser: argparse.ArgumentParser,
                            *, default_width=1280, default_height=720,
                            default_fps=200, default_port=8096):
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
    parser.add_argument("--detect-rate", type=float, default=0.0,
                        help="max detector calls per second; <=0 means every new frame")
    parser.add_argument("--no-web", action="store_true")
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=default_port)
    parser.add_argument("--web-quality", type=int, default=65)
    parser.add_argument("--web-fps", type=float, default=15.0)
    parser.add_argument("--stream-scale", type=float, default=0.75)
    parser.add_argument("--overlay-rate", type=float, default=0.0)
    parser.add_argument("--always-overlay", action="store_true")
    parser.add_argument("--stats-interval", type=float, default=2.0)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--serial-port", default=None)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--record", default=None,
                        help="Record session to this directory")
    parser.add_argument("--replay", default=None,
                        help="Replay from this session directory")
    parser.add_argument("--replay-mode", choices=["asap", "realtime"],
                        default="asap")
    parser.add_argument("--replay-loop", action="store_true")
    parser.add_argument("--csv-latency", default=None,
                        help="Log per-frame latency to CSV file")
    return parser


def config_from_args(args, *, title="Q6A YOLO NPU"):
    return HighSpeedYoloConfig(
        device=args.device,
        width=int(args.width),
        height=int(args.height),
        fps=int(args.fps),
        fourcc=args.fourcc,
        camera_backend=args.camera_backend,
        gst_decoder=args.gst_decoder,
        detect_rate=float(args.detect_rate),
        web_host=args.web_host,
        web_port=int(args.web_port),
        web_quality=int(args.web_quality),
        web_fps=float(args.web_fps),
        stream_scale=float(args.stream_scale),
        overlay_rate=float(args.overlay_rate),
        stats_interval=float(args.stats_interval),
        no_web=bool(args.no_web),
        always_overlay=bool(args.always_overlay),
        show=bool(args.show),
        title=title,
        csv_latency=getattr(args, "csv_latency", "") or "",
    )


class HighSpeedYoloRuntime:
    """Threaded camera, TensorRT detector, Web preview and optional serial loop."""

    def __init__(self, detector_factory: Callable[[], object],
                 config: HighSpeedYoloConfig,
                 *, engine_name="", draw_fn=None,
                 serial_link=None, serial_payload="target"):
        self.detector_factory = detector_factory
        self.config = config
        self.engine_name = engine_name
        self.draw_fn = draw_fn or draw_detection
        self.serial_link = serial_link
        self.serial_payload = serial_payload

        self.running = False
        self.raw = {"frame": None, "seq": 0, "ts": 0.0}
        self.raw_lock = threading.Lock()
        self.latest = {"frame": None, "result": None, "seq": 0, "ts": 0.0}
        self.latest_lock = threading.Lock()
        self.log_buffer = []
        self.log_lock = threading.Lock()
        self.threads = []
        self.stream = None

        self.recorder = None
        self.replay_dir = None

        # Latency tracker
        self.latency_tracker = None

        # Config manager (set by app before run())
        self.config_mgr = None

        self.status = {
            "engine": os.path.basename(engine_name) if engine_name else "TensorRT",
            "camera": {
                "device": config.device or "auto",
                "device_name": "",
                "resolution": f"{config.width}x{config.height}",
                "fourcc": config.fourcc,
                "actual_fps": config.fps,
                "backend": config.camera_backend,
            },
            "target": {
                "cx": 0.0, "cy": 0.0, "err_x": 0.0, "err_y": 0.0,
                "confidence": 0.0, "status": "INIT",
                "class_name": "", "class_id": -1,
            },
            "perf": {
                "capture_fps": 0.0, "detect_fps": 0.0,
                "infer_ms": 0.0, "stream_fps": 0.0, "jpeg_ms": 0.0,
                "detection_count": 0, "frame_age_ms": 0.0,
                "frames_total": 0, "detect_total": 0, "frames_skipped": 0,
                "detect_rate_limit": config.detect_rate,
                "web_fps_limit": config.web_fps,
                "stream_scale": config.stream_scale,
            },
            "latency": {},
            "serial": {
                "serial_ok": bool(serial_link),
                "serial_port": "",
                "send_rate": 0,
            },
            "thermal": {},
            "preview": {
                "width": 0, "height": 0, "fps": 0, "client_count": 0,
            },
            "model": {"error": ""},
        }

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self.log_lock:
            self.log_buffer.append(line)
            del self.log_buffer[:-200]
        print(line, flush=True)

    def _signal_handler(self, _sig, _frame):
        self.running = False
        print("\n[STOP] Shutting down...", flush=True)

    def run(self):
        self.running = True
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Start recorder if configured
        if self.recorder:
            self.recorder.start()
            self.log(f"[REC] recording to {self.recorder.session_dir}")

        if not self.config.no_web:
            self._start_web()
        self._start_worker(self._capture_thread, "camera-capture")
        self._start_worker(self._detect_thread, "yolo-detect")
        if not self.config.no_web:
            self._start_worker(self._preview_thread, "preview")
        self._start_worker(self._stats_thread, "stats")

        try:
            while self.running:
                time.sleep(0.2)
        finally:
            self.running = False
            if self.recorder:
                rstats = self.recorder.stop()
                self.log(f"[REC] saved {rstats['frames_written']} frames, "
                         f"{rstats['frames_dropped']} dropped")
            for thread in self.threads:
                thread.join(timeout=3.0)
                if thread.is_alive():
                    self.log(f"[WARN] thread did not stop cleanly: {thread.name}")
            if self.serial_link:
                self.serial_link.close()
            self.log("[DONE] exited")

    def _start_worker(self, target, name):
        thread = threading.Thread(target=target, daemon=False, name=name)
        self.threads.append(thread)
        thread.start()

    def _start_web(self):
        from vision_framework.web import MjpegStream, create_dashboard_app
        self.stream = MjpegStream(
            quality=self.config.web_quality,
            max_fps=self.config.web_fps,
            scale=self.config.stream_scale,
            encode_without_clients=self.config.always_overlay,
        )

        def get_status():
            if self.stream:
                self.status["preview"]["client_count"] = self.stream.client_count
                self.status["perf"]["stream_fps"] = round(float(self.stream.stream_fps), 1)
                self.status["perf"]["jpeg_ms"] = round(float(self.stream.encode_ms), 1)
            return dict(self.status)

        app = create_dashboard_app(
            self.stream,
            get_status=get_status,
            title=self.config.title,
        )
        with self.log_lock:
            app.log_msg = lambda msg: self.log(msg)
        thread = threading.Thread(
            target=lambda: app.run(
                host=self.config.web_host,
                port=int(self.config.web_port),
                threaded=True,
                debug=False,
                use_reloader=False,
            ),
            daemon=True,
            name="web",
        )
        thread.start()
        self.log(f"[WEB] http://{self.config.web_host}:{self.config.web_port}")

    def _capture_thread(self):
        cap, dev, name, w, h, fps = open_camera(
            device=self.config.device,
            fourcc=self.config.fourcc,
            width=self.config.width,
            height=self.config.height,
            fps=self.config.fps,
            backend=self.config.camera_backend,
            gst_decoder=self.config.gst_decoder,
            replay_dir=self.replay_dir,
        )
        if cap is None:
            self.status["target"]["status"] = "CAMERA_ERROR"
            self.log("[ERROR] camera open failed")
            return

        self.status["camera"].update({
            "device": dev or "unknown",
            "device_name": name or "",
            "resolution": f"{w}x{h}",
            "actual_fps": round(float(fps), 1),
            "backend": self.config.camera_backend,
        })
        self.log(f"[CAMERA] {dev} {name} {w}x{h}@{fps:.1f}")

        seq = 0
        win_t = time.monotonic()
        win_n = 0
        last_success = time.monotonic()
        watchdog_timeout = 5.0
        try:
            while self.running:
                elapsed_since_frame = time.monotonic() - last_success
                if elapsed_since_frame > watchdog_timeout:
                    self.log(f"[WATCHDOG] no frame for {elapsed_since_frame:.1f}s")
                    last_success = time.monotonic()

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.001)
                    continue
                seq += 1
                now = time.monotonic()
                last_success = now
                with self.raw_lock:
                    self.raw["frame"] = frame
                    self.raw["seq"] = seq
                    self.raw["ts"] = now
                self.status["perf"]["frames_total"] = seq
                # Record frame (non-blocking, no-op if recorder is None)
                if self.recorder:
                    self.recorder.submit_frame(frame, capture_ts=now)
                win_n += 1
                if now - win_t >= 1.0:
                    self.status["perf"]["capture_fps"] = round(win_n / (now - win_t), 1)
                    win_t = now
                    win_n = 0
        finally:
            cap.release()
            self.log("[CAMERA] released")

    def _detect_thread(self):
        # Initialize latency tracker
        if self.config.csv_latency:
            from vision_framework.utils.latency import LatencyTracker
            self.latency_tracker = LatencyTracker(
                window_size=200, csv_path=self.config.csv_latency)
            self.log(f"[LATENCY] CSV logging to {self.config.csv_latency}")

        self.log("[DETECT] loading detector")
        detector = self.detector_factory()
        self.status["model"]["error"] = getattr(detector, "error", "") or ""
        self.log(f"[DETECT] ready name={getattr(detector, 'name', 'yolo')} "
                 f"error={self.status['model']['error']}")

        interval = 1.0 / self.config.detect_rate if self.config.detect_rate > 0 else 0.0
        next_t = 0.0
        last_seq = 0
        win_t = time.monotonic()
        win_n = 0
        try:
            while self.running:
                now = time.monotonic()
                if interval > 0 and now < next_t:
                    time.sleep(min(0.002, next_t - now))
                    continue
                with self.raw_lock:
                    frame = self.raw["frame"]
                    seq = self.raw["seq"]
                    ts = self.raw["ts"]
                if frame is None or seq == last_seq:
                    time.sleep(0.001)
                    continue

                if last_seq:
                    self.status["perf"]["frames_skipped"] += max(0, seq - last_seq - 1)
                last_seq = seq
                if interval > 0:
                    next_t = time.monotonic() + interval
                self.status["perf"]["frame_age_ms"] = round((time.monotonic() - ts) * 1000.0, 1)

                # Latency: record stages
                lat = self.latency_tracker.new_record(seq) if self.latency_tracker else None

                result = detector.detect(frame)

                # Record postprocess timestamp (detect includes preprocess+infer+postprocess)
                if lat:
                    lat.t_postprocess = time.perf_counter()

                self._update_status(frame, result)
                self._send_serial(result, frame)

                # Record serial timestamp
                if lat:
                    lat.t_serial = time.perf_counter()
                    self.latency_tracker.record(lat)
                    self.status["latency"] = self.latency_tracker.stats()
                with self.latest_lock:
                    self.latest["frame"] = frame
                    self.latest["result"] = result
                    self.latest["seq"] = seq
                    self.latest["ts"] = time.monotonic()

                win_n += 1
                self.status["perf"]["detect_total"] += 1
                now = time.monotonic()
                if now - win_t >= 1.0:
                    self.status["perf"]["detect_fps"] = round(win_n / (now - win_t), 1)
                    win_t = now
                    win_n = 0
        finally:
            if self.latency_tracker:
                self.latency_tracker.close()
            close = getattr(detector, "close", None)
            if callable(close):
                close()

    def _preview_thread(self):
        if self.stream is None:
            return
        limit = self.config.overlay_rate if self.config.overlay_rate > 0 else self.config.web_fps
        interval = 1.0 / limit if limit and limit > 0 else 0.0
        next_t = 0.0
        last_seq = 0

        while self.running:
            if self.stream.client_count <= 0 and not self.config.always_overlay:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            if interval > 0 and now < next_t:
                time.sleep(min(0.01, next_t - now))
                continue

            with self.latest_lock:
                frame = self.latest["frame"]
                result = self.latest["result"]
                seq = self.latest["seq"]
            if frame is None or result is None or seq == last_seq:
                time.sleep(0.005)
                continue

            vis = frame.copy()
            self.draw_fn(vis, result, self.status["perf"]["detect_fps"])
            self.stream.update_frame(vis)
            last_seq = seq
            if interval > 0:
                next_t = time.monotonic() + interval

    def _update_status(self, frame, result):
        h, w = frame.shape[:2]
        detections = result.extra.get("all_detections", []) if result else []
        class_name = result.extra.get("class_name", "") if result and result.ok else ""
        class_id = result.extra.get("class_id", -1) if result and result.ok else -1
        tx = float(result.target_x if result else 0.0)
        ty = float(result.target_y if result else 0.0)
        self.status["perf"].update({
            "infer_ms": round(float(result.infer_ms if result else 0.0), 1),
            "detection_count": len(detections) if detections else (1 if result and result.ok else 0),
        })
        self.status["target"].update({
            "cx": round(tx, 1),
            "cy": round(ty, 1),
            "err_x": round(float(result.extra.get("err_x", tx - w / 2.0)) if result else 0.0, 1),
            "err_y": round(float(result.extra.get("err_y", ty - h / 2.0)) if result else 0.0, 1),
            "confidence": round(float(result.confidence if result else 0.0), 4),
            "status": "OK" if result and result.ok else "LOST",
            "class_name": class_name,
            "class_id": class_id,
        })
        self.status["preview"].update({
            "width": w,
            "height": h,
            "fps": self.status["perf"]["detect_fps"],
        })
        self.status["model"]["error"] = result.extra.get("error", "") if result else ""

    def _send_serial(self, result, frame):
        if not self.serial_link or not result or not result.ok:
            return
        h, w = frame.shape[:2]
        if self.serial_payload == "error":
            payload = struct.pack(
                "<Bfff",
                0x10,
                float(result.extra.get("err_x", result.target_x - w / 2.0)),
                float(result.extra.get("err_y", result.target_y - h / 2.0)),
                float(result.confidence),
            )
        else:
            payload = struct.pack(
                "<Bfff", 0x10,
                float(result.target_x), float(result.target_y),
                float(result.confidence),
            )
        try:
            self.serial_link.send_payload(payload)
            self.status["serial"]["serial_ok"] = True
        except Exception as exc:
            self.status["serial"]["serial_ok"] = False
            if self.status["perf"]["detect_total"] % 50 == 0:
                self.log(f"[WARN] serial send failed: {exc}")

    def _read_thermal(self) -> dict:
        """Read Jetson thermal zones (best-effort, no-op on non-Jetson)."""
        thermal = {}
        zones = [
            ("cpu", "/sys/class/thermal/thermal_zone0/temp"),
            ("gpu", "/sys/class/thermal/thermal_zone1/temp"),
            ("board", "/sys/class/thermal/thermal_zone2/temp"),
        ]
        for name, path in zones:
            try:
                with open(path, "rb") as f:
                    raw = f.read()
                if raw is None or not raw.strip():
                    continue
                thermal[name] = int(raw.strip()) / 1000.0
            except (OSError, ValueError, TypeError):
                pass
        return thermal

    def _stats_thread(self):
        while self.running:
            time.sleep(max(0.2, self.config.stats_interval))
            if not self.running:
                break
            p = self.status["perf"]
            t = self.status["target"]
            # Read thermal (best-effort)
            self.status["thermal"] = self._read_thermal()
            thermal = self.status.get("thermal", {})
            thermal_warn = ""
            cpu_temp = thermal.get("cpu", 0)
            if cpu_temp > 80:
                thermal_warn = f" [THERMAL WARN cpu={cpu_temp:.0f}C]"

            lat = self.status.get("latency", {})
            g2g = lat.get("glass_to_glass", {})
            lat_str = ""
            if g2g.get("p50"):
                lat_str = (f" g2g_p50={g2g['p50']:.1f}ms"
                           f" g2g_p99={g2g['p99']:.1f}ms")
            self.log(
                f"[STATS] cap={p['capture_fps']:.1f} det={p['detect_fps']:.1f} "
                f"stream={p['stream_fps']:.1f} infer={p['infer_ms']:.1f}ms "
                f"jpeg={p['jpeg_ms']:.1f}ms skipped={p['frames_skipped']} "
                f"status={t['status']} n={p['detection_count']}{lat_str}{thermal_warn}"
            )
