#!/usr/bin/env python3
"""
Payload 编解码示例测试。

测试各种常见的 payload 设计方式是否能正确通过帧壳传输。

运行：
    python -m pytest tests/test_payload_examples.py -v
    python tests/test_payload_examples.py
"""

import struct
import json
import sys
import os

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.comm.protocol import encode_frame, decode_frame


def test_struct_payload():
    """定长 struct payload。"""
    msg_id, x, y, conf = 0x10, 320, 240, 95
    payload = struct.pack("<BhhB", msg_id, x, y, conf)

    frame = encode_frame(payload)
    decoded = decode_frame(frame)

    msg_id2, x2, y2, conf2 = struct.unpack("<BhhB", decoded)
    assert msg_id2 == msg_id
    assert x2 == x
    assert y2 == y
    assert conf2 == conf


def test_float_struct_payload():
    """浮点 struct payload。"""
    yaw, pitch = 45.0, -15.0
    payload = struct.pack("<ff", yaw, pitch)

    frame = encode_frame(payload)
    decoded = decode_frame(frame)

    yaw2, pitch2 = struct.unpack("<ff", decoded)
    assert abs(yaw2 - yaw) < 0.001
    assert abs(pitch2 - pitch) < 0.001


def test_msg_id_payload():
    """msg_id + body 格式。"""
    msg_id = 0x20
    body = struct.pack("<ff", 45.0, -15.0)
    payload = struct.pack("B", msg_id) + body

    frame = encode_frame(payload)
    decoded = decode_frame(frame)

    assert decoded[0] == msg_id
    yaw, pitch = struct.unpack("<ff", decoded[1:])
    assert abs(yaw - 45.0) < 0.001
    assert abs(pitch - (-15.0)) < 0.001


def test_tlv_payload():
    """TLV 格式 payload。"""
    tlv = b""
    # TLV 1: 坐标
    coord = struct.pack("<hh", 320, 240)
    tlv += struct.pack("BB", 0x01, len(coord)) + coord
    # TLV 2: 置信度
    conf = struct.pack("<f", 0.95)
    tlv += struct.pack("BB", 0x02, len(conf)) + conf

    frame = encode_frame(tlv)
    decoded = decode_frame(frame)

    # 解析 TLV
    results = {}
    offset = 0
    while offset < len(decoded):
        ttype = decoded[offset]
        tlen = decoded[offset + 1]
        tvalue = decoded[offset + 2: offset + 2 + tlen]
        offset += 2 + tlen

        if ttype == 0x01:
            results['coord'] = struct.unpack("<hh", tvalue)
        elif ttype == 0x02:
            results['conf'] = struct.unpack("<f", tvalue)[0]

    assert results['coord'] == (320, 240)
    assert abs(results['conf'] - 0.95) < 0.001


def test_json_payload():
    """JSON 格式 payload。"""
    data = {"x": 320, "y": 240, "conf": 0.95, "mode": "tracking"}
    payload = json.dumps(data).encode("utf-8")

    frame = encode_frame(payload)
    decoded = decode_frame(frame)

    data2 = json.loads(decoded)
    assert data2 == data


def test_binary_blob_payload():
    """纯二进制 blob payload。"""
    payload = bytes(range(256))

    frame = encode_frame(payload)
    decoded = decode_frame(frame)

    assert decoded == payload


def test_unicode_text_payload():
    """Unicode 文本 payload。"""
    text = "你好世界 Hello 🎯"
    payload = text.encode("utf-8")

    frame = encode_frame(payload)
    decoded = decode_frame(frame)

    assert decoded.decode("utf-8") == text


# ── 运行所有测试 ──────────────────────────────────────────────

def run_all_tests():
    """不依赖 pytest 的测试运行器。"""
    tests = [
        test_struct_payload,
        test_float_struct_payload,
        test_msg_id_payload,
        test_tlv_payload,
        test_json_payload,
        test_binary_blob_payload,
        test_unicode_text_payload,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
            print(f"  ✓ {test_fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"  ✗ {test_fn.__name__}: {e}")

    print(f"\n结果: {passed} 通过, {failed} 失败, 共 {passed + failed} 个测试")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    print("Payload 编解码示例测试")
    print("=" * 50)
    sys.exit(run_all_tests())
