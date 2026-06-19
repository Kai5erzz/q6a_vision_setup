"""
Web 叠加层工具。

提供在视频流上叠加信息的功能。
"""

import cv2
import numpy as np


def add_text_overlay(frame, lines, position="top-left",
                     color=(0, 255, 0), bg_color=(0, 0, 0)):
    """在帧上添加文字叠加层。

    Args:
        frame:    BGR 图像
        lines:    文字行列表
        position: 位置 ("top-left", "top-right", "bottom-left", "bottom-right")
        color:    文字颜色 (B, G, R)
        bg_color: 背景颜色

    Returns:
        添加文字后的帧副本。
    """
    vis = frame.copy()
    h, w = vis.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    line_height = 20

    # 计算位置
    if "bottom" in position:
        y_start = h - 10 - len(lines) * line_height
    else:
        y_start = 25

    if "right" in position:
        x_start = w - 200
    else:
        x_start = 10

    for i, line in enumerate(lines):
        y = y_start + i * line_height

        # 背景
        (tw, th), _ = cv2.getTextSize(line, font, font_scale, thickness)
        cv2.rectangle(vis, (x_start - 2, y - th - 4),
                      (x_start + tw + 2, y + 4), bg_color, -1)

        # 文字
        cv2.putText(vis, line, (x_start, y),
                    font, font_scale, color, thickness)

    return vis


def add_fps_overlay(frame, fps, position="top-right"):
    """添加 FPS 显示。"""
    return add_text_overlay(frame, [f"FPS: {fps:.1f}"],
                            position=position, color=(0, 255, 0))


def add_detection_overlay(frame, result, position="top-left"):
    """添加检测结果信息。"""
    lines = [
        f"ok: {result.ok}",
        f"x={result.target_x:.1f} y={result.target_y:.1f}",
        f"conf={result.confidence:.3f}",
    ]
    color = (0, 255, 0) if result.ok else (0, 0, 255)
    return add_text_overlay(frame, lines, position=position, color=color)
