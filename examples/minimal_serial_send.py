#!/usr/bin/env python3
"""
最小串口发送示例。

演示如何使用 vision_framework.comm 发送自定义 payload。

用法：
    python examples/minimal_serial_send.py --port /dev/ttyUSB0
"""

import sys
import os
import struct
import time
import argparse

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.comm.serial_link import SerialLink
from vision_framework.comm.protocol import encode_frame


def main():
    parser = argparse.ArgumentParser(description="最小串口发送示例")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="串口设备")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    args = parser.parse_args()

    print(f"打开串口: {args.port} @ {args.baud}")

    with SerialLink(args.port, args.baud) as link:
        print("开始发送... (Ctrl+C 停止)")

        count = 0
        while True:
            # 方式 1: 直接发送 bytes
            # 用户自定义 payload: msg_id(1) + x(i16) + y(i16) + conf(u8)
            x = 320 + int(100 * (count % 100) / 100)  # 模拟移动
            y = 240
            confidence = 95

            payload = struct.pack("<BhhB", 0x10, x, y, confidence)
            link.send_payload(payload)

            count += 1
            if count % 100 == 0:
                print(f"已发送 {count} 帧, TX={link.tx_count}")

            time.sleep(0.005)  # 200Hz


if __name__ == "__main__":
    main()
