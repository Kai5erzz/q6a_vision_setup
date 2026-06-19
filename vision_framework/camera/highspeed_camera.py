"""
高速摄像头工具。

扫描 V4L2 设备，解析支持的格式和帧率，选择最佳模式。
从 vision_app/highspeed_camera.py 整理而来。
"""

import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class FrameSize:
    width: int
    height: int
    fps_list: List[float] = field(default_factory=list)


@dataclass
class FormatEntry:
    fourcc: str
    description: str
    sizes: List[FrameSize] = field(default_factory=list)


@dataclass
class CameraProfile:
    device: str
    name: str
    driver: str
    formats: List[FormatEntry] = field(default_factory=list)
    supported_modes: List[str] = field(default_factory=list)


CAMERA_KEYWORDS = [
    "usb3.0", "usb camera", "s02", "uvc", "camera",
    "1080p", "webcam", "hd", "global shutter",
]

EXCLUDE_KEYWORDS = [
    "venus", "encoder", "decoder", "codec", "qcom",
]


def _run(cmd, timeout=5.0):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except Exception:
        return ""


def _probe_device_name(dev_path):
    basename = os.path.basename(dev_path)
    name = ""
    driver = ""

    sysfs = f"/sys/class/video4linux/{basename}/name"
    if os.path.isfile(sysfs):
        try:
            with open(sysfs) as f:
                name = f.read().strip()
        except Exception:
            pass

    driver_link = f"/sys/class/video4linux/{basename}/device/driver"
    if os.path.islink(driver_link):
        try:
            driver = os.path.basename(os.readlink(driver_link))
        except Exception:
            pass

    if not name:
        info = _run(["v4l2-ctl", "-d", dev_path, "--info"])
        for line in info.splitlines():
            if "Card type" in line:
                name = line.split(":", 1)[-1].strip()
            if "Driver name" in line:
                driver = line.split(":", 1)[-1].strip()

    return name, driver


def _parse_formats(dev_path):
    output = _run(["v4l2-ctl", "-d", dev_path, "--list-formats-ext"])
    if not output:
        return []

    formats = []
    current_fmt = None
    current_size = None

    for line in output.splitlines():
        line = line.strip()

        m = re.match(r"\[\d+\]:\s+'(\w+)'\s+\((.+)\)", line)
        if m:
            current_fmt = FormatEntry(fourcc=m.group(1), description=m.group(2))
            formats.append(current_fmt)
            current_size = None
            continue

        m = re.match(r"Size:\s+Discrete\s+(\d+)x(\d+)", line)
        if m and current_fmt:
            current_size = FrameSize(width=int(m.group(1)), height=int(m.group(2)))
            current_fmt.sizes.append(current_size)
            continue

        m = re.match(r"Interval:\s+Discrete\s+[\d.]+s\s+\(([\d.]+)\s+fps\)", line)
        if m and current_size:
            current_size.fps_list.append(float(m.group(1)))
            continue

    return formats


def scan_devices(max_dev=10, verbose=False):
    """扫描 /dev/video0..max_dev 并返回摄像头配置列表。"""
    profiles = []
    for i in range(max_dev):
        dev = f"/dev/video{i}"
        if not os.path.exists(dev):
            continue

        name, driver = _probe_device_name(dev)
        formats = _parse_formats(dev)

        modes = []
        for fmt in formats:
            for sz in fmt.sizes:
                for fps in sz.fps_list:
                    modes.append(f"{sz.width}x{sz.height} {fmt.fourcc} {fps:.0f}fps")

        profiles.append(CameraProfile(
            device=dev, name=name, driver=driver,
            formats=formats, supported_modes=modes,
        ))

    return profiles


def is_camera_device(profile):
    """检查是否为真实摄像头设备。"""
    name_lower = profile.name.lower() + " " + profile.driver.lower()
    for kw in EXCLUDE_KEYWORDS:
        if kw in name_lower:
            return False
    return len(profile.formats) > 0


def find_camera_profiles(profiles):
    """过滤出真实摄像头设备。"""
    return [p for p in profiles if is_camera_device(p)]


_YUV_ALIASES = {"YUYV", "YUY2", "UYVY", "YUV", "YUV422", "YUV2"}
_MJPEG_ALIASES = {"MJPG", "MJPEG"}


def _normalize_fourcc(target):
    t = target.upper()
    if t in _MJPEG_ALIASES or t == "MJPG":
        return _MJPEG_ALIASES
    if t in _YUV_ALIASES or t in ("YUV", "YUYV"):
        return _YUV_ALIASES
    return {t}


def find_best_mode(profile, target_w, target_h, target_fourcc, target_fps):
    """查找最接近目标的摄像头模式。"""
    acceptable_fmts = _normalize_fourcc(target_fourcc)
    best = None
    best_delta = float('inf')

    for fmt in profile.formats:
        if fmt.fourcc.upper() not in acceptable_fmts:
            continue
        for sz in fmt.sizes:
            if sz.width != target_w or sz.height != target_h:
                continue
            for fps in sz.fps_list:
                delta = abs(fps - target_fps)
                if delta < best_delta:
                    best_delta = delta
                    best = (fmt.fourcc, sz.width, sz.height, fps, delta)

    return best
