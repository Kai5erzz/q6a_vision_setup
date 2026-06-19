#!/usr/bin/env python3
"""
最小串口接收示例。

演示如何使用 vision_framework.comm 接收和解析自定义 payload。

用法：
    python examples/minimal_serial_recv.py --port /dev/ttyUSB0
"""

import sys
import os
import struct
import time
import argparse

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.comm.serial_link import SerialLink


def main():
    parser = argparse.ArgumentParser(description="最小串口接收示例")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="串口设备")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--hex", action="store_true", help="显示原始十六进制")
    args = parser.parse_args()

    print(f"打开串口: {args.port} @ {args.baud}")
    print("等待数据... (Ctrl+C 停止)")

    with SerialLink(args.port, args.baud) as link:
        rx_count = 0
        last_stat_time = time.monotonic()

        while True:
            payloads = link.read_payloads()

            for payload in payloads:
                rx_count += 1

                if args.hex:
                    print(f"[{rx_count}] ({len(payload)}B) {payload.hex()}")
                    continue

                # 用户自行解析 payload
                # 假设格式: msg_id(1) + x(i16) + y(i16) + conf(u8)
                if len(payload) >= 6:
                    msg_id, x, y, conf = struct.unpack_from("<BhhB", payload)
                    print(f"[{rx_count}] msg=0x{msg_id:02X} "
                          f"x={x} y={y} conf={conf}")
                else:
                    print(f"[{rx_count}] ({len(payload)}B) {payload.hex()}")

            # 每秒输出统计
            now = time.monotonic()
            if now - last_stat_time >= 1.0:
                stats = link.stats
                print(f"  [STATS] rx={stats.rx_frames} "
                      f"crc_err={stats.crc_errors} "
                      f"sync_loss={stats.sync_losses} "
                      f"fps={stats.fps}")
                last_stat_time = now


if __name__ == "__main__":
    main()
