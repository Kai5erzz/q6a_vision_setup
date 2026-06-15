#!/usr/bin/env python3
"""
High-Speed Camera Utility for Q6A Vision Setup.

Scans V4L2 devices, parses supported formats/framerates,
and selects the best mode for a given target.

Usage:
    python3 highspeed_camera.py [--scan] [--target 1280x720 MJPG 200]
"""

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FrameSize:
    width: int
    height: int
    fps_list: List[float] = field(default_factory=list)


@dataclass
class FormatEntry:
    fourcc: str        # e.g. "MJPG", "YUYV"
    description: str
    sizes: List[FrameSize] = field(default_factory=list)


@dataclass
class CameraProfile:
    device: str            # e.g. "/dev/video2"
    name: str              # V4L2 device name
    driver: str
    formats: List[FormatEntry] = field(default_factory=list)
    supported_modes: List[str] = field(default_factory=list)  # human-readable


# ---------------------------------------------------------------------------
# Keywords for identifying USB cameras (not Venus encoder/decoder)
# ---------------------------------------------------------------------------

CAMERA_KEYWORDS = [
    "usb3.0", "usb camera", "s02", "uvc", "camera",
    "1080p", "webcam", "hd", "global shutter",
]

EXCLUDE_KEYWORDS = [
    "venus", "encoder", "decoder", "codec", "qcom",
]


# ---------------------------------------------------------------------------
# V4L2 parsing
# ---------------------------------------------------------------------------

def _run(cmd: List[str], timeout: float = 5.0) -> str:
    """Run a command and return stdout."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except Exception:
        return ""


def _probe_device_name(dev_path: str) -> Tuple[str, str]:
    """Read V4L2 device name and driver from sysfs or v4l2-ctl."""
    basename = os.path.basename(dev_path)
    name = ""
    driver = ""

    # sysfs name
    sysfs = f"/sys/class/video4linux/{basename}/name"
    if os.path.isfile(sysfs):
        try:
            with open(sysfs) as f:
                name = f.read().strip()
        except Exception:
            pass

    # sysfs driver
    driver_link = f"/sys/class/video4linux/{basename}/device/driver"
    if os.path.islink(driver_link):
        try:
            driver = os.path.basename(os.readlink(driver_link))
        except Exception:
            pass

    # fallback: v4l2-ctl --info
    if not name:
        info = _run(["v4l2-ctl", "-d", dev_path, "--info"])
        for line in info.splitlines():
            if "Card type" in line:
                name = line.split(":", 1)[-1].strip()
            if "Driver name" in line:
                driver = line.split(":", 1)[-1].strip()

    return name, driver


def _parse_formats(dev_path: str) -> List[FormatEntry]:
    """Parse v4l2-ctl --list-formats-ext output."""
    output = _run(["v4l2-ctl", "-d", dev_path, "--list-formats-ext"])
    if not output:
        return []

    formats = []
    current_fmt = None
    current_size = None

    for line in output.splitlines():
        line = line.strip()

        # Format line: [0]: 'MJPG' (Motion-JPEG)
        m = re.match(r"\[\d+\]:\s+'(\w+)'\s+\((.+)\)", line)
        if m:
            current_fmt = FormatEntry(fourcc=m.group(1), description=m.group(2))
            formats.append(current_fmt)
            current_size = None
            continue

        # Size line: Size: Discrete 1280x720
        m = re.match(r"Size:\s+Discrete\s+(\d+)x(\d+)", line)
        if m and current_fmt:
            current_size = FrameSize(width=int(m.group(1)), height=int(m.group(2)))
            current_fmt.sizes.append(current_size)
            continue

        # Interval line: Interval: Discrete 0.005s (200.000 fps)
        m = re.match(r"Interval:\s+Discrete\s+[\d.]+s\s+\(([\d.]+)\s+fps\)", line)
        if m and current_size:
            current_size.fps_list.append(float(m.group(1)))
            continue

    return formats


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

def scan_devices(max_dev: int = 10, verbose: bool = False) -> List[CameraProfile]:
    """Scan /dev/video0..max_dev and return camera profiles."""
    profiles = []

    for i in range(max_dev):
        dev = f"/dev/video{i}"
        if not os.path.exists(dev):
            continue

        name, driver = _probe_device_name(dev)
        if verbose:
            print(f"  {dev}: name={name!r} driver={driver!r}")

        formats = _parse_formats(dev)

        # Build human-readable mode list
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


def is_camera_device(profile: CameraProfile) -> bool:
    """Check if a profile looks like a real camera (not Venus etc.)."""
    name_lower = profile.name.lower() + " " + profile.driver.lower()
    for kw in EXCLUDE_KEYWORDS:
        if kw in name_lower:
            return False
    # Must have at least one capture format
    return len(profile.formats) > 0


def find_camera_profiles(profiles: List[CameraProfile]) -> List[CameraProfile]:
    """Filter to only real camera devices."""
    return [p for p in profiles if is_camera_device(p)]


# ---------------------------------------------------------------------------
# Mode matching
# ---------------------------------------------------------------------------

# Normalized aliases
_YUV_ALIASES = {"YUYV", "YUY2", "UYVY", "YUV", "YUV422", "YUV2"}
_MJPEG_ALIASES = {"MJPG", "MJPEG"}


def _normalize_fourcc(target: str) -> set:
    """Return the set of acceptable V4L2 fourcc codes for a target format."""
    t = target.upper()
    if t in _MJPEG_ALIASES or t == "MJPG":
        return _MJPEG_ALIASES
    if t in _YUV_ALIASES or t in ("YUV", "YUYV"):
        return _YUV_ALIASES
    return {t}


def find_best_mode(profile: CameraProfile,
                   target_w: int, target_h: int,
                   target_fourcc: str, target_fps: float
                   ) -> Optional[Tuple[str, int, int, float, float]]:
    """Find the closest supported mode to the target.

    Returns (fourcc, width, height, fps, fps_delta) or None.
    Prioritizes exact resolution match, then closest FPS.
    """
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


def find_all_matching_modes(profile: CameraProfile,
                            target_w: int, target_h: int,
                            target_fourcc: str) -> List[Tuple[str, int, int, float]]:
    """Find all modes matching resolution and format (any FPS)."""
    acceptable_fmts = _normalize_fourcc(target_fourcc)
    results = []
    for fmt in profile.formats:
        if fmt.fourcc.upper() not in acceptable_fmts:
            continue
        for sz in fmt.sizes:
            if sz.width == target_w and sz.height == target_h:
                for fps in sz.fps_list:
                    results.append((fmt.fourcc, sz.width, sz.height, fps))
    return results


# ---------------------------------------------------------------------------
# Predefined test modes
# ---------------------------------------------------------------------------

TEST_MODES = [
    (1280, 720, "MJPG", 200),
    (1280, 720, "YUYV", 100),
    (640, 480, "MJPG", 400),
    (640, 480, "YUYV", 400),
    (640, 512, "MJPG", 400),
    (640, 512, "YUYV", 400),
]


def print_profile(profile: CameraProfile):
    """Pretty-print a camera profile."""
    print(f"\n{'='*60}")
    print(f"Device:   {profile.device}")
    print(f"Name:     {profile.name}")
    print(f"Driver:   {profile.driver}")
    print(f"Formats:  {len(profile.formats)}")
    for fmt in profile.formats:
        print(f"  [{fmt.fourcc}] {fmt.description}")
        for sz in fmt.sizes:
            fps_str = ", ".join(f"{f:.0f}" for f in sz.fps_list)
            print(f"    {sz.width}x{sz.height} @ {fps_str} fps")
    print(f"Total modes: {len(profile.supported_modes)}")


def print_mode_check(profile: CameraProfile):
    """Check all predefined test modes against this profile."""
    print(f"\n--- Mode compatibility check for {profile.device} ---")
    for w, h, fourcc, fps in TEST_MODES:
        result = find_best_mode(profile, w, h, fourcc, fps)
        if result:
            f, rw, rh, rfps, delta = result
            status = "OK" if delta < 1.0 else f"~{rfps:.0f}fps (delta={delta:.0f})"
            print(f"  {w}x{h} {fourcc} {fps}fps -> {status}")
        else:
            # Try any format at this resolution
            found = False
            for fmt in profile.formats:
                for sz in fmt.sizes:
                    if sz.width == w and sz.height == h:
                        avail = ", ".join(f"{f:.0f}" for f in sz.fps_list)
                        print(f"  {w}x{h} {fourcc} {fps}fps -> NOT SUPPORTED (have {fmt.fourcc} @ {avail})")
                        found = True
                        break
                if found:
                    break
            if not found:
                print(f"  {w}x{h} {fourcc} {fps}fps -> NOT SUPPORTED (resolution not found)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="High-Speed Camera Scanner")
    parser.add_argument("--scan", action="store_true", help="Scan all devices")
    parser.add_argument("--target", nargs=4, metavar=("W", "H", "FMT", "FPS"),
                        help="Check target mode")
    parser.add_argument("--max-dev", type=int, default=10)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    print("[HIGHSPEED CAMERA] Scanning V4L2 devices...")
    profiles = scan_devices(max_dev=args.max_dev, verbose=args.verbose)

    cameras = find_camera_profiles(profiles)
    non_cameras = [p for p in profiles if p not in cameras]

    if non_cameras:
        print(f"\nNon-camera devices skipped: {[p.device for p in non_cameras]}")

    if not cameras:
        print("[WARNING] No camera devices found!")
        return

    for cam in cameras:
        print_profile(cam)
        print_mode_check(cam)

    if args.target:
        w, h, fmt, fps = int(args.target[0]), int(args.target[1]), args.target[2], float(args.target[3])
        print(f"\n--- Target: {w}x{h} {fmt} {fps}fps ---")
        for cam in cameras:
            result = find_best_mode(cam, w, h, fmt, fps)
            if result:
                f, rw, rh, rfps, delta = result
                print(f"  {cam.device}: BEST MATCH = {rw}x{rh} {f} {rfps:.0f}fps (delta={delta:.0f})")
            else:
                print(f"  {cam.device}: NO MATCH")


if __name__ == "__main__":
    main()
