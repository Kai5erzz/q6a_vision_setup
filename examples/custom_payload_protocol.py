#!/usr/bin/env python3
"""
自定义 payload 协议示例。

演示几种常见的 payload 设计方式：
A. 定长 struct
B. msg_id + payload
C. TLV 格式
D. 调试用 JSON

用法：
    python examples/custom_payload_protocol.py
"""

import sys
import os
import struct
import json

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.comm.protocol import encode_frame, decode_frame


def demo_struct():
    """方式 A: 定长 struct。"""
    print("=== 方式 A: 定长 struct ===")

    # 定义: msg_id(u8) + x(i16) + y(i16) + confidence(u8)
    msg_id = 0x10
    x, y = 320, 240
    confidence = 95

    payload = struct.pack("<BhhB", msg_id, x, y, confidence)
    print(f"  Payload: {payload.hex()} ({len(payload)} 字节)")

    frame = encode_frame(payload)
    print(f"  帧: {frame.hex()} ({len(frame)} 字节)")

    # 解码
    decoded = decode_frame(frame)
    assert decoded == payload
    msg_id2, x2, y2, conf2 = struct.unpack("<BhhB", decoded)
    print(f"  解码: msg=0x{msg_id2:02X} x={x2} y={y2} conf={conf2}")
    print()


def demo_msg_id_payload():
    """方式 B: msg_id + payload。"""
    print("=== 方式 B: msg_id + payload ===")

    # 第一个字节是 msg_id，后面是该消息类型的数据
    msg_id = 0x20  # 云台控制命令
    # 云台数据: yaw(f32) + pitch(f32)
    yaw, pitch = 45.0, -15.0
    body = struct.pack("<ff", yaw, pitch)
    payload = struct.pack("B", msg_id) + body

    print(f"  Payload: {payload.hex()} ({len(payload)} 字节)")
    frame = encode_frame(payload)
    decoded = decode_frame(frame)

    msg_id2 = decoded[0]
    yaw2, pitch2 = struct.unpack("<ff", decoded[1:])
    print(f"  解码: msg=0x{msg_id2:02X} yaw={yaw2} pitch={pitch2}")
    print()


def demo_tlv():
    """方式 C: TLV 格式。"""
    print("=== 方式 C: TLV 格式 ===")

    # TLV: type(u8) + length(u8) + value(N bytes)
    # 可以在一个 payload 中放多个 TLV
    tlv_data = b""

    # TLV 1: 目标坐标 (type=0x01)
    coord_data = struct.pack("<hh", 320, 240)
    tlv_data += struct.pack("BB", 0x01, len(coord_data)) + coord_data

    # TLV 2: 置信度 (type=0x02)
    conf_data = struct.pack("<f", 0.95)
    tlv_data += struct.pack("BB", 0x02, len(conf_data)) + conf_data

    # TLV 3: 模式字符串 (type=0x03)
    mode_data = b"tracking"
    tlv_data += struct.pack("BB", 0x03, len(mode_data)) + mode_data

    print(f"  TLV 数据: {tlv_data.hex()} ({len(tlv_data)} 字节)")

    frame = encode_frame(tlv_data)
    decoded = decode_frame(frame)

    # 解析 TLV
    offset = 0
    while offset < len(decoded):
        ttype = decoded[offset]
        tlen = decoded[offset + 1]
        tvalue = decoded[offset + 2: offset + 2 + tlen]
        offset += 2 + tlen

        if ttype == 0x01:
            x, y = struct.unpack("<hh", tvalue)
            print(f"  TLV 0x01: x={x} y={y}")
        elif ttype == 0x02:
            conf, = struct.unpack("<f", tvalue)
            print(f"  TLV 0x02: confidence={conf}")
        elif ttype == 0x03:
            print(f"  TLV 0x03: mode={tvalue.decode()}")
    print()


def demo_json():
    """方式 D: 调试用 JSON。"""
    print("=== 方式 D: 调试用 JSON ===")

    data = {
        "target": {"x": 320, "y": 240},
        "confidence": 0.95,
        "mode": "tracking",
        "debug": True,
    }

    payload = json.dumps(data).encode("utf-8")
    print(f"  JSON: {data}")
    print(f"  Payload: {len(payload)} 字节")

    frame = encode_frame(payload)
    decoded = decode_frame(frame)
    data2 = json.loads(decoded)
    print(f"  解码: {data2}")
    print()


def main():
    print("自定义 payload 协议示例")
    print("=" * 50)
    print()

    demo_struct()
    demo_msg_id_payload()
    demo_tlv()
    demo_json()

    print("所有示例运行完毕！")
    print()
    print("重要提示：")
    print("  协议层只负责帧壳（SOF + LEN + PAYLOAD + CRC + EOF）")
    print("  PAYLOAD 的含义由用户自行定义")
    print("  上下位机只要统一 payload 格式即可通信")


if __name__ == "__main__":
    main()
