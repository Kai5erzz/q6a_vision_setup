#!/usr/bin/env python3
"""
自定义视觉应用模板。

用户可以基于此模板快速创建自己的视觉任务。

用法：
    python examples/custom_app_template/app.py
"""

import sys
import os
import struct
import argparse

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from detector import MyDetector
from vision_framework.runtime.vision_loop import VisionLoop
from vision_framework.comm.serial_link import SerialLink
from vision_framework.utils.draw import draw_detection
from vision_framework.web.mjpeg import MjpegStream
from vision_framework.web.dashboard import create_dashboard_app

import threading


def main():
    parser = argparse.ArgumentParser(description="自定义视觉应用")
    parser.add_argument("--device", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--port", default=None, help="串口设备")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--web-port", type=int, default=8094)
    args = parser.parse_args()

    # 1. 创建检测器
    detector = MyDetector()

    # 2. 创建串口连接（可选）
    serial_link = None
    if args.port:
        serial_link = SerialLink(args.port, args.baud)
        serial_link.open()

    # 3. 创建 Web 预览
    stream = MjpegStream()
    app = create_dashboard_app(
        stream,
        get_status=lambda: {'detector': detector.name, 'serial': 'on' if serial_link else 'off'},
        title="自定义视觉应用")

    # 4. 创建视觉循环
    def on_result(frame, result, fps):
        # 绘制叠加层
        vis = draw_detection(frame, result)
        stream.update_frame(vis)

        # 串口发送
        if serial_link and result.ok:
            payload = struct.pack("<BffB", 0x10,
                                  result.target_x, result.target_y,
                                  result.confidence)
            serial_link.send_payload(payload)

    loop = VisionLoop(
        detector=detector,
        on_result=on_result,
        camera_device=args.device,
        camera_width=args.width,
        camera_height=args.height,
        headless=True,
    )

    # 5. 启动
    t = threading.Thread(target=loop.run, daemon=True)
    t.start()

    print(f"[WEB] http://0.0.0.0:{args.web_port}")
    app.run(host="0.0.0.0", port=args.web_port, threaded=True)


if __name__ == "__main__":
    main()
