#!/usr/bin/env python3
"""
E2025 靶纸检测应用入口。

基于 vision_framework 的 E2025 靶纸识别，支持 Web 预览。

用法：
    python apps/e2025_target/app.py
    python apps/e2025_target/app.py --device /dev/video2
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))


def main():
    parser = argparse.ArgumentParser(description="E2025 靶纸检测应用")
    parser.add_argument("--device", default=None, help="摄像头设备路径")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=200)
    parser.add_argument("--web-port", type=int, default=8094)
    parser.add_argument("--fast-mode", action="store_true")
    parser.add_argument("--target-only", action="store_true")
    args = parser.parse_args()

    # 使用现有的 E2025 检测器（不破坏原有代码）
    from vision_app.e2025_detector import E2025Detector

    detector = E2025Detector(
        fast_mode=args.fast_mode,
        target_only=args.target_only,
    )

    print(f"[APP] E2025 靶纸检测")
    print(f"[APP] fast_mode={args.fast_mode}, target_only={args.target_only}")

    # 使用通用视觉循环
    from vision_framework.runtime.vision_loop import VisionLoop

    def on_result(frame, result, fps):
        # 可以在这里添加 Web 预览、串口发送等
        pass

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


if __name__ == "__main__":
    main()
