"""
通用绘图工具。

提供检测结果叠加绘制功能。
"""

import cv2
import numpy as np

from vision_framework.detection.base import DetectionResult


def draw_detection(frame, result: DetectionResult, color=(0, 255, 0),
                   show_center=True, show_bbox=True, show_info=True,
                   info_lines=None):
    """在帧上绘制检测结果。

    Args:
        frame:       BGR 图像（会修改副本）
        result:      DetectionResult 对象
        color:       绘图颜色 (B, G, R)
        show_center: 是否绘制目标中心点
        show_bbox:   是否绘制边界框
        show_info:   是否显示信息文字
        info_lines:  额外信息行列表

    Returns:
        绘制后的帧副本。
    """
    vis = frame.copy()
    h, w = vis.shape[:2]

    # 画面中心十字线（灰色）
    fcx, fcy = w // 2, h // 2
    cv2.drawMarker(vis, (fcx, fcy), (180, 180, 180),
                   cv2.MARKER_CROSS, 30, 1)

    if result.ok:
        tcx = int(result.target_x)
        tcy = int(result.target_y)

        # 目标中心点
        if show_center:
            cv2.circle(vis, (tcx, tcy), 6, color, -1)
            cv2.line(vis, (fcx, fcy), (tcx, tcy), color, 1)

        # 边界框
        if show_bbox and result.bbox is not None:
            x1, y1, x2, y2 = result.bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

    # 信息文字
    if show_info:
        lines = [
            f"ok: {result.ok}",
            f"x={result.target_x:.1f} y={result.target_y:.1f}",
            f"conf={result.confidence:.3f}",
        ]
        if info_lines:
            lines.extend(info_lines)
        for i, line in enumerate(lines):
            cv2.putText(vis, line, (10, 25 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return vis


def draw_yellow_overlay(frame, result, capture_fps=0.0, send_hz=0.0):
    """绘制黄色色块检测叠加层（与旧版 yellow_tracker_serial_hs.py 一致）。

    Args:
        frame: BGR 图像
        result: 检测结果字典（旧版格式）或 DetectionResult
        capture_fps: 采集帧率
        send_hz: 发送频率

    Returns:
        绘制后的帧副本。
    """
    vis = frame.copy()
    h, w = vis.shape[:2]

    # 兼容旧版字典格式
    if isinstance(result, dict):
        status = result.get('status', 'OK' if result.get('ok', False) else 'LOST')
        cx = result.get('cx', result.get('target_x', 0))
        cy = result.get('cy', result.get('target_y', 0))
        err_x = result.get('err_x', 0)
        err_y = result.get('err_y', 0)
        area = result.get('area', 0)
        conf = result.get('confidence', 0)
        detect_ms = result.get('detect_ms', 0)
        bbox = result.get('bbox', None)
    else:
        status = 'OK' if result.ok else 'LOST'
        cx = result.target_x
        cy = result.target_y
        err_x = result.extra.get('err_x', 0)
        err_y = result.extra.get('err_y', 0)
        area = result.extra.get('area', 0)
        conf = result.confidence
        detect_ms = result.extra.get('detect_ms', 0)
        bbox = result.bbox

    fcx, fcy = w // 2, h // 2
    # 画面中心灰色十字（与旧版一致：size=20, thickness=1）
    cv2.drawMarker(vis, (fcx, fcy), (180, 180, 180),
                   cv2.MARKER_CROSS, 20, 1)

    if status == 'OK' and bbox is not None:
        x1, y1, x2, y2 = bbox
        # 黄色矩形框
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        tcx, tcy = int(cx), int(cy)
        # 黄色实心圆点（半径5，与旧版一致）
        cv2.circle(vis, (tcx, tcy), 5, (0, 255, 255), -1)
        # 画面中心到目标中心的连线
        cv2.line(vis, (fcx, fcy), (tcx, tcy), (0, 200, 200), 1)

    # 单行信息文字（与旧版格式一致）
    info = (f"cap={capture_fps:.0f} send={send_hz:.0f} "
            f"detect={detect_ms:.1f}ms err=({err_x},{err_y}) conf={conf}")
    cv2.putText(vis, info, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1)

    return vis
