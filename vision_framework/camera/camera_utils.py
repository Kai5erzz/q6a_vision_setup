"""
Camera helpers for Radxa Dragon Q6A.

The Q6A image path defaults to a low-latency GStreamer appsink pipeline.  For
the current high-speed USB camera, MJPG is still decoded by the CPU because the
installed system exposes v4l2h264dec/v4l2h265dec/v4l2vp9dec but no v4l2jpegdec
or Qualcomm JPEG decoder element.
"""

import os
import re
import shutil
import subprocess
from functools import lru_cache

import cv2

CAMERA_KEYWORDS = ["USB Camera", "1080P", "UVC", "Camera"]
BAD_DEVICE_KEYWORDS = ["venus", "encoder", "decoder", "codec"]


def fourcc_str(code):
    """Convert an OpenCV FOURCC integer to a four-character string."""
    try:
        return "".join([chr((int(code) >> 8 * i) & 0xFF) for i in range(4)])
    except Exception:
        return "????"


def _probe_device_name(dev_path):
    """Read V4L2 device name from sysfs."""
    try:
        basename = os.path.basename(dev_path)
        sysfs = f"/sys/class/video4linux/{basename}/name"
        if os.path.isfile(sysfs):
            with open(sysfs, encoding="utf-8", errors="replace") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


@lru_cache(maxsize=64)
def gst_has_element(element):
    """Return True when a GStreamer element is available."""
    if not shutil.which("gst-inspect-1.0"):
        return False
    try:
        proc = subprocess.run(
            ["gst-inspect-1.0", element],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _gst_fraction(fps):
    try:
        value = float(fps)
    except Exception:
        value = 30.0
    if value <= 0:
        value = 30.0
    if abs(value - round(value)) < 0.001:
        return f"{int(round(value))}/1"
    return f"{int(round(value * 1000))}/1000"


def build_gstreamer_pipeline(device, fourcc="MJPG", width=640, height=480, fps=350):
    """Build an OpenCV-compatible GStreamer pipeline for V4L2 cameras."""
    fmt = (fourcc or "MJPG").upper()
    mode = resolve_v4l2_mode(device, fmt, width, height, fps)
    width = mode["width"]
    height = mode["height"]
    fps = mode["fps"]
    fr = _gst_fraction(fps)
    base = (
        f"v4l2src device={device} io-mode=2 do-timestamp=true ! "
    )

    if fmt in ("MJPG", "MJPEG", "JPEG"):
        # Q6A currently has jpegdec, not a hardware JPEG decoder element.
        return (
            base
            + f"image/jpeg,width={int(width)},height={int(height)},framerate={fr} ! "
            + "queue leaky=downstream max-size-buffers=1 ! "
            + "jpegdec ! videoconvert ! video/x-raw,format=BGR ! "
            + "appsink drop=true max-buffers=1 sync=false"
        )

    if fmt in ("YUYV", "YUY2"):
        return (
            base
            + f"video/x-raw,format=YUY2,width={int(width)},height={int(height)},framerate={fr} ! "
            + "queue leaky=downstream max-size-buffers=1 ! "
            + "videoconvert ! video/x-raw,format=BGR ! "
            + "appsink drop=true max-buffers=1 sync=false"
        )

    if fmt in ("H264", "AVC1") and gst_has_element("v4l2h264dec"):
        return (
            base
            + f"video/x-h264,width={int(width)},height={int(height)},framerate={fr} ! "
            + "h264parse ! v4l2h264dec ! videoconvert ! video/x-raw,format=BGR ! "
            + "appsink drop=true max-buffers=1 sync=false"
        )

    if fmt in ("H265", "HEVC") and gst_has_element("v4l2h265dec"):
        return (
            base
            + f"video/x-h265,width={int(width)},height={int(height)},framerate={fr} ! "
            + "h265parse ! v4l2h265dec ! videoconvert ! video/x-raw,format=BGR ! "
            + "appsink drop=true max-buffers=1 sync=false"
        )

    return None


def _open_v4l2_camera(device_path, fourcc="MJPG", width=640, height=480, fps=350):
    cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def _open_gstreamer_camera(device_path, fourcc="MJPG", width=640, height=480, fps=350):
    pipeline = build_gstreamer_pipeline(device_path, fourcc, width, height, fps)
    if not pipeline:
        return None, ""

    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        cap.release()
        return None, pipeline
    return cap, pipeline


def open_capture(device_path, fourcc="MJPG", width=640, height=480, fps=350, backend="auto"):
    """Open a camera and return (cap, backend_used, pipeline_or_empty)."""
    backend = (backend or "auto").lower()
    if backend == "gst":
        backend = "gstreamer"
    if backend == "opencv":
        backend = "v4l2"
    if backend not in ("auto", "gstreamer", "v4l2"):
        raise ValueError(f"Unsupported camera backend: {backend}")

    if backend in ("auto", "gstreamer"):
        cap, pipeline = _open_gstreamer_camera(device_path, fourcc, width, height, fps)
        if cap is not None:
            print(f"[CAMERA] GStreamer pipeline: {pipeline}")
            return cap, "gstreamer", pipeline
        if backend == "gstreamer":
            print(f"[ERROR] Failed to open GStreamer camera pipeline: {pipeline}")
            return None, "gstreamer", pipeline
        if pipeline:
            print("[WARN] GStreamer camera open failed; falling back to V4L2.")

    cap = _open_v4l2_camera(device_path, fourcc, width, height, fps)
    if cap is None:
        return None, "v4l2", ""
    return cap, "v4l2", ""


def list_v4l2_modes(device="/dev/video2"):
    """Parse `v4l2-ctl --list-formats-ext` into mode dictionaries."""
    if not shutil.which("v4l2-ctl"):
        return []
    try:
        proc = subprocess.run(
            ["v4l2-ctl", "-d", device, "--list-formats-ext"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []

    modes = []
    current_fourcc = None
    current_size = None
    fmt_re = re.compile(r"\[\d+\]: '([^']+)'")
    size_re = re.compile(r"Size: Discrete (\d+)x(\d+)")
    fps_re = re.compile(r"\(([\d.]+) fps\)")

    for line in proc.stdout.splitlines():
        fmt_m = fmt_re.search(line)
        if fmt_m:
            current_fourcc = fmt_m.group(1)
            current_size = None
            continue
        size_m = size_re.search(line)
        if size_m:
            current_size = (int(size_m.group(1)), int(size_m.group(2)))
            continue
        fps_m = fps_re.search(line)
        if fps_m and current_fourcc and current_size:
            modes.append({
                "width": current_size[0],
                "height": current_size[1],
                "fourcc": current_fourcc,
                "fps": float(fps_m.group(1)),
            })

    return modes


def resolve_v4l2_mode(device="/dev/video2", fourcc="MJPG", width=640, height=480, fps=350):
    """Resolve requested mode to a discrete V4L2 mode.

    Some UVC cameras round unsupported frame intervals. The current Q6A camera,
    for example, exposes 640x480 MJPG at 400/200/120/60fps; requesting 350fps is
    accepted by V4L2 as 400fps, but GStreamer caps must use the exact 400/1.
    """
    requested = {
        "width": int(width),
        "height": int(height),
        "fourcc": (fourcc or "MJPG").upper(),
        "fps": float(fps or 0),
    }
    modes = list_v4l2_modes(device)
    if not modes:
        return requested

    exact = [
        m for m in modes
        if m["fourcc"].upper() == requested["fourcc"]
        and m["width"] == requested["width"]
        and m["height"] == requested["height"]
    ]
    if not exact:
        return requested

    target = requested["fps"]
    if target <= 0:
        return max(exact, key=lambda m: m["fps"])

    # Prefer the smallest supported rate that is >= requested. This maps 350 to
    # 400 and 180 to 200 without dropping to a slower mode.
    above = [m for m in exact if m["fps"] >= target - 0.01]
    if above:
        return min(above, key=lambda m: m["fps"])
    return max(exact, key=lambda m: m["fps"])


def choose_best_mode(device="/dev/video2", min_fps=0, prefer_fourcc=("MJPG", "H264", "H265")):
    """Choose a high-throughput mode from v4l2-ctl output."""
    modes = list_v4l2_modes(device)
    if not modes:
        return None
    filtered = [m for m in modes if m["fps"] >= float(min_fps or 0)]
    if not filtered:
        filtered = modes

    prefer_rank = {fmt: i for i, fmt in enumerate(prefer_fourcc)}

    def score(m):
        fmt_rank = prefer_rank.get(m["fourcc"], 99)
        pixels = m["width"] * m["height"]
        return (fmt_rank, -m["fps"], -pixels)

    return sorted(filtered, key=score)[0]


def auto_detect_camera(fourcc="MJPG", width=640, height=480, fps=350, verbose=True):
    """Scan /dev/video0-9 and return the most likely real camera."""
    candidates = []

    for i in range(10):
        dev = f"/dev/video{i}"
        if not os.path.exists(dev):
            continue

        name = _probe_device_name(dev)
        name_lower = name.lower()

        score = 0
        for kw in CAMERA_KEYWORDS:
            if kw.lower() in name_lower:
                score += 50
        for bad in BAD_DEVICE_KEYWORDS:
            if bad in name_lower:
                score -= 200

        modes = list_v4l2_modes(dev)
        if modes:
            score += 20
            if any(m["fourcc"] == fourcc and m["width"] == width and m["height"] == height for m in modes):
                score += 20
            if any(m["fps"] >= fps * 0.8 for m in modes):
                score += 10
        else:
            cap = _open_v4l2_camera(dev, fourcc, width, height, fps)
            if cap is None:
                continue
            ret, _ = cap.read()
            cap.release()
            if not ret:
                continue

        candidates.append((score, dev, name))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: (-x[0], x[1]))
    best = candidates[0]
    if verbose:
        print(f"[CAMERA] auto detected: {best[1]} ({best[2]})")
    return best[1], best[2]


def open_camera(device=None, fourcc="MJPG", width=640, height=480, fps=350,
                auto=True, backend="auto", gst_decoder=None, replay_dir=None):
    """Open a camera.

    Returns:
        (cap, device_path, device_name, actual_w, actual_h, actual_fps)
    """
    if replay_dir:
        from vision_framework.record.replay_source import ReplaySource
        src = ReplaySource(replay_dir, mode="asap")
        actual_w, actual_h = src.resolution
        print(f"[CAMERA] replay {replay_dir} {actual_w}x{actual_h} ({src.total_frames} frames)")
        return src, replay_dir, "replay", actual_w, actual_h, 30.0

    device_path = device
    device_name = ""

    if device_path is None and auto:
        print("[CAMERA] auto detecting camera...")
        device_path, device_name = auto_detect_camera(
            fourcc=fourcc, width=width, height=height, fps=fps)
        if device_path is None:
            print("[ERROR] camera not found. Use --device to specify one.")
            return None, None, None, None, None, None
        print(f"[CAMERA] selected {device_path}: {device_name}")
    elif device_path is None:
        print("[ERROR] device is not specified and auto detection is disabled.")
        return None, None, None, None, None, None
    else:
        device_name = _probe_device_name(device_path)

    cap, backend_used, _pipeline = open_capture(
        device_path, fourcc=fourcc, width=width, height=height, fps=fps,
        backend=backend)
    if cap is None:
        print(f"[ERROR] cannot open camera {device_path} with backend={backend}")
        return None, None, None, None, None, None

    if backend_used == "gstreamer":
        mode = resolve_v4l2_mode(device_path, fourcc, width, height, fps)
        actual_w = int(mode["width"])
        actual_h = int(mode["height"])
        actual_fps = float(mode["fps"])
        actual_fourcc = mode["fourcc"]
    else:
        actual_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(
        f"[CAMERA] {device_path} {device_name} "
        f"{actual_w}x{actual_h} {actual_fps:.1f}fps {actual_fourcc} "
        f"backend={backend_used}"
    )

    return cap, device_path, device_name, actual_w, actual_h, actual_fps
