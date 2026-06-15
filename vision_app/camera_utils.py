#!/usr/bin/env python3
"""
Camera utility functions for Q6A Vision Setup.
Shared across all vision scripts.
"""

import os
import sys
import cv2
import numpy as np

CAMERA_KEYWORDS = ["USB Camera", "1080P", "UVC", "Camera"]


def fourcc_str(code):
    """Convert FOURCC int to 4-char string."""
    return "".join([chr((code >> 8 * i) & 0xFF) for i in range(4)])


def _probe_device_name(dev_path):
    """Read V4L2 device name from sysfs."""
    try:
        basename = os.path.basename(dev_path)
        sysfs = f"/sys/class/video4linux/{basename}/name"
        if os.path.isfile(sysfs):
            with open(sysfs) as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def auto_detect_camera(fourcc="MJPG", width=1280, height=720, fps=30, verbose=True):
    """Scan /dev/video0-9 and return the best camera device path and name.
    
    Returns:
        (device_path, device_name) or (None, None) if nothing found.
    """
    candidates = []

    for i in range(10):
        dev = f"/dev/video{i}"
        if not os.path.exists(dev):
            continue

        name = _probe_device_name(dev)

        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue

        fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)

        ok_count = 0
        for _ in range(10):
            ret, _ = cap.read()
            if ret:
                ok_count += 1
        cap.release()

        if ok_count < 8:
            continue

        score = 0
        name_lower = name.lower()
        for kw in CAMERA_KEYWORDS:
            if kw.lower() in name_lower:
                score += 10
        for bad in ["venus", "encoder", "decoder", "codec"]:
            if bad in name_lower:
                score -= 100

        candidates.append((score, dev, name))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: (-x[0], x[1]))
    best = candidates[0]
    return best[1], best[2]


def open_camera(device=None, fourcc="MJPG", width=1280, height=720, fps=30, auto=True):
    """Open camera with auto-detection support.
    
    Returns:
        (cap, device_path, device_name, actual_w, actual_h, actual_fps)
    """
    device_path = device
    device_name = ""
    
    if device_path is None and auto:
        print("[CAMERA] Auto-detecting camera...")
        device_path, device_name = auto_detect_camera(fourcc=fourcc, width=width, height=height, fps=fps)
        if device_path is None:
            print("[ERROR] No camera found. Plug in a USB camera or use --device.")
            return None, None, None, None, None, None
        print(f"[CAMERA] selected {device_path}: {device_name}")
    elif device_path is None:
        print("[ERROR] No --device specified and --no-auto-device is set.")
        return None, None, None, None, None, None
    
    cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {device_path}")
        return None, None, None, None, None, None
    
    fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"[INFO] FOURCC: {fourcc_str(actual_fourcc)}  Resolution: {actual_w}x{actual_h}  FPS: {actual_fps:.1f}")
    
    return cap, device_path, device_name, actual_w, actual_h, actual_fps
