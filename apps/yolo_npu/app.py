#!/usr/bin/env python3
"""
NPU YOLO 检测应用入口。

基于 vision_framework 的 NPU 加速 YOLO 检测。

用法：
    python apps/yolo_npu/app.py
    python apps/yolo_npu/app.py --device /dev/video2 --person-only
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))


def main():
    parser = argparse.ArgumentParser(description="NPU YOLO 检测应用")
    parser.add_argument("--device", default=None, help="摄像头设备路径")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--person-only", action="store_true")
    parser.add_argument("--web-port", type=int, default=8094)
    parser.add_argument("--port", default=None, help="串口设备路径")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    # 使用现有的 NPU YOLO 检测器
    from vision_app.npu_yolo_detector import YoloNpuDetector

    detector = YoloNpuDetector(person_only=args.person_only)

    print(f"[APP] NPU YOLO 检测")
    print(f"[APP] person_only={args.person_only}")

    # 串口
    serial_link = None
    if args.port:
        from vision_framework.comm.serial_link import SerialLink
        serial_link = SerialLink(args.port, args.baud)
        serial_link.open()
        print(f"[SERIAL] 已打开 {args.port} @ {args.baud}")

    # 使用通用视觉循环
    from vision_framework.runtime.vision_loop import VisionLoop
    import struct

    def on_result(frame, result, fps):
        if serial_link and result.ok:
            payload = struct.pack("<Bfff", 0x10,
                                  result.target_x, result.target_y,
                                  result.confidence)
            serial_link.send_payload(payload)

    loop = VisionLoop(
        detector=detector,
        on_result=on_result,
        camera_device=args.device,
        camera_width=args.width,
        camera_height=args.height,
        camera_fps=args.fps,
        headless=True,
    )
    loop.run()

    if serial_link:
        serial_link.close()


if __name__ == "__main__":
    main()
