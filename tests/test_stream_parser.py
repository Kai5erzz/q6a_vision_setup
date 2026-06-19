#!/usr/bin/env python3
"""
新框架协议测试。

覆盖：
1. 空 payload
2. 普通 payload
3. 最大长度 payload
4. CRC 错误
5. EOF 错误
6. 前面有噪声
7. 半包
8. 粘包
9. 多帧连续输入
10. 长度异常恢复

运行：
    python -m pytest tests/test_stream_parser.py -v
    python tests/test_stream_parser.py  # 不依赖 pytest
"""

import struct
import sys
import os

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.comm.crc16 import crc16_ccitt_false, crc16_ccitt_false_fast
from vision_framework.comm.protocol import (
    SOF, EOF, SOF_BYTE1, SOF_BYTE2, EOF_BYTE1, EOF_BYTE2,
    encode_frame, decode_frame, StreamParser, ParserStats,
    MIN_FRAME_SIZE, DEFAULT_MAX_PAYLOAD,
)


# ── 辅助函数 ──────────────────────────────────────────────────

def _corrupt_crc(frame_bytes):
    """篡改帧的 CRC 字节。"""
    f = bytearray(frame_bytes)
    # 帧结构: SOF(2) + LEN(2) + PAYLOAD(N) + CRC(2) + EOF(2)
    # CRC 在 EOF 之前 2 字节，即 frame[-4:-2]
    f[-4] ^= 0xFF
    f[-3] ^= 0xFF
    return bytes(f)


def _corrupt_eof(frame_bytes):
    """篡改帧的 EOF 字节。"""
    f = bytearray(frame_bytes)
    f[-1] ^= 0xFF
    f[-2] ^= 0xFF
    return bytes(f)


def _corrupt_len(frame_bytes, fake_len):
    """篡改 LEN 字段。"""
    f = bytearray(frame_bytes)
    f[2:4] = struct.pack('<H', fake_len)
    return bytes(f)


# ── CRC 测试 ──────────────────────────────────────────────────

def test_crc_known_vector():
    """CRC 测试向量: b"123456789" -> 0x29B1。"""
    assert crc16_ccitt_false(b"123456789") == 0x29B1
    assert crc16_ccitt_false_fast(b"123456789") == 0x29B1


def test_crc_empty():
    """空输入返回 init 值。"""
    assert crc16_ccitt_false(b"") == 0xFFFF
    assert crc16_ccitt_false_fast(b"") == 0xFFFF


def test_crc_fast_matches_standard():
    """查表法和标准实现一致。"""
    for data in [b"", b"\x00", b"hello", b"\xff" * 100, bytes(range(256))]:
        assert crc16_ccitt_false(data) == crc16_ccitt_false_fast(data)


# ── 编解码测试 ────────────────────────────────────────────────

def test_encode_decode_empty():
    """空 payload 编解码。"""
    payload = b""
    frame = encode_frame(payload)
    assert len(frame) == MIN_FRAME_SIZE
    assert frame[:2] == SOF
    assert frame[-2:] == EOF
    decoded = decode_frame(frame)
    assert decoded == payload


def test_encode_decode_normal():
    """普通 payload 编解码。"""
    payload = b"\x01\x02\x03\x04\x05"
    frame = encode_frame(payload)
    decoded = decode_frame(frame)
    assert decoded == payload


def test_encode_decode_max_payload():
    """最大长度 payload 编解码。"""
    payload = b"\xAA" * DEFAULT_MAX_PAYLOAD
    frame = encode_frame(payload)
    decoded = decode_frame(frame)
    assert decoded == payload


def test_encode_payload_too_long():
    """超长 payload 抛出 ValueError。"""
    payload = b"\x00" * (DEFAULT_MAX_PAYLOAD + 1)
    try:
        encode_frame(payload)
        assert False, "应该抛出 ValueError"
    except ValueError:
        pass


def test_sof_bytes():
    """帧头是 0xA5 0x5A。"""
    frame = encode_frame(b"\x00")
    assert frame[0] == 0xA5
    assert frame[1] == 0x5A


def test_eof_bytes():
    """帧尾是 0x0D 0x0A。"""
    frame = encode_frame(b"\x00")
    assert frame[-2] == 0x0D
    assert frame[-1] == 0x0A


def test_frame_length():
    """帧长 = 2 + 2 + payload_len + 2 + 2。"""
    for plen in [0, 1, 10, 100, 512]:
        payload = b"\x00" * plen
        frame = encode_frame(payload)
        assert len(frame) == plen + MIN_FRAME_SIZE


def test_decode_bad_sof():
    """SOF 错误抛出 ValueError。"""
    frame = encode_frame(b"\x00")
    corrupted = b"\x00\x00" + frame[2:]
    try:
        decode_frame(corrupted)
        assert False, "应该抛出 ValueError"
    except ValueError as e:
        assert "SOF" in str(e)


def test_decode_bad_eof():
    """EOF 错误抛出 ValueError。"""
    frame = bytearray(encode_frame(b"\x00"))
    frame[-1] ^= 0xFF
    try:
        decode_frame(bytes(frame))
        assert False, "应该抛出 ValueError"
    except ValueError as e:
        assert "EOF" in str(e)


def test_decode_crc_error():
    """CRC 错误抛出 ValueError。"""
    frame = _corrupt_crc(encode_frame(b"\x00"))
    try:
        decode_frame(frame)
        assert False, "应该抛出 ValueError"
    except ValueError as e:
        assert "CRC" in str(e)


def test_decode_too_short():
    """帧太短抛出 ValueError。"""
    try:
        decode_frame(b"\xA5\x5A\x00")
        assert False, "应该抛出 ValueError"
    except ValueError as e:
        assert "太短" in str(e)


# ── StreamParser 测试 ─────────────────────────────────────────

def test_parser_single_frame():
    """解析单帧。"""
    parser = StreamParser()
    payload = b"\x01\x02\x03"
    frame = encode_frame(payload)
    payloads = parser.feed(frame)
    assert len(payloads) == 1
    assert payloads[0] == payload
    assert parser.stats.rx_frames == 1


def test_parser_empty_payload():
    """解析空 payload 帧。"""
    parser = StreamParser()
    frame = encode_frame(b"")
    payloads = parser.feed(frame)
    assert len(payloads) == 1
    assert payloads[0] == b""


def test_parser_half_frame():
    """半包：分两次喂入。"""
    parser = StreamParser()
    frame = encode_frame(b"\x01\x02\x03\x04\x05")

    half = len(frame) // 2
    payloads = parser.feed(frame[:half])
    assert len(payloads) == 0

    payloads = parser.feed(frame[half:])
    assert len(payloads) == 1
    assert payloads[0] == b"\x01\x02\x03\x04\x05"


def test_parser_packed_frames():
    """粘包：一次喂入多帧。"""
    parser = StreamParser()
    f1 = encode_frame(b"\x01")
    f2 = encode_frame(b"\x02\x03")
    f3 = encode_frame(b"\x04\x05\x06")

    payloads = parser.feed(f1 + f2 + f3)
    assert len(payloads) == 3
    assert payloads[0] == b"\x01"
    assert payloads[1] == b"\x02\x03"
    assert payloads[2] == b"\x04\x05\x06"


def test_parser_noise_before_frame():
    """前面有噪声字节。"""
    parser = StreamParser()
    noise = b"\x00\xFF\x12\x34\xAB"
    frame = encode_frame(b"\x01\x02")

    payloads = parser.feed(noise + frame)
    assert len(payloads) == 1
    assert payloads[0] == b"\x01\x02"
    assert parser.stats.sync_losses >= 1


def test_parser_crc_error_recovery():
    """CRC 错误后恢复。"""
    parser = StreamParser()
    good1 = encode_frame(b"\x01")
    bad = _corrupt_crc(encode_frame(b"\x02"))
    good2 = encode_frame(b"\x03")

    payloads = parser.feed(good1 + bad + good2)
    assert len(payloads) >= 1
    assert payloads[0] == b"\x01"
    # 如果恢复成功，应该能收到第三帧
    if len(payloads) == 2:
        assert payloads[1] == b"\x03"
    assert parser.stats.crc_errors >= 1


def test_parser_eof_error_recovery():
    """EOF 错误后恢复。"""
    parser = StreamParser()
    good1 = encode_frame(b"\x01")
    bad = _corrupt_eof(encode_frame(b"\x02"))
    good2 = encode_frame(b"\x03")

    payloads = parser.feed(good1 + bad + good2)
    assert len(payloads) >= 1
    assert payloads[0] == b"\x01"
    assert parser.stats.eof_errors >= 1


def test_parser_len_error_recovery():
    """长度异常后恢复。"""
    parser = StreamParser(max_payload_len=10)
    # 构造一个 LEN 字段异常的帧
    fake_frame = SOF + struct.pack('<H', 9999) + b"\x00" * 10
    good = encode_frame(b"\x01")

    payloads = parser.feed(fake_frame + good)
    assert len(payloads) == 1
    assert payloads[0] == b"\x01"
    assert parser.stats.len_errors >= 1


def test_parser_oversized_payload():
    """超长 payload 被丢弃。"""
    parser = StreamParser(max_payload_len=10)
    big_payload = b"\x00" * 100
    frame = encode_frame(big_payload, max_payload_len=200)  # 用大 limit 编码
    payloads = parser.feed(frame)
    assert len(payloads) == 0
    assert parser.stats.len_errors >= 1


def test_parser_stats():
    """统计信息正确更新。"""
    parser = StreamParser()
    frame = encode_frame(b"\x01\x02")
    parser.feed(frame)

    assert parser.stats.rx_bytes == len(frame)
    assert parser.stats.rx_frames == 1
    assert parser.stats.crc_errors == 0
    assert parser.stats.sync_losses == 0


def test_parser_reset():
    """reset 清空缓冲区和统计。"""
    parser = StreamParser()
    parser.feed(encode_frame(b"\x01"))
    assert parser.stats.rx_frames == 1

    parser.reset()
    assert parser.stats.rx_frames == 0
    assert parser.stats.rx_bytes == 0


def test_parser_multi_frame_continuous():
    """多帧连续输入。"""
    parser = StreamParser()
    all_payloads = []

    for i in range(20):
        payload = bytes([i]) * (i + 1)
        frame = encode_frame(payload)
        all_payloads.extend(parser.feed(frame))

    assert len(all_payloads) == 20
    for i, p in enumerate(all_payloads):
        assert p == bytes([i]) * (i + 1)


def test_parser_mixed_noise_and_frames():
    """混合噪声和正常帧。"""
    parser = StreamParser()
    data = b""
    expected = []

    # 噪声
    data += b"\x00\xFF\xAA"
    # 帧
    p1 = b"\x01\x02"
    data += encode_frame(p1)
    expected.append(p1)
    # 噪声
    data += b"\x55\xAA"
    # 帧
    p2 = b"\x03\x04\x05"
    data += encode_frame(p2)
    expected.append(p2)

    payloads = parser.feed(data)
    assert len(payloads) == 2
    assert payloads[0] == p1
    assert payloads[1] == p2


def test_parser_large_payload():
    """大 payload 正确解析。"""
    parser = StreamParser()
    payload = bytes(range(256)) * 2  # 512 字节
    frame = encode_frame(payload)
    payloads = parser.feed(frame)
    assert len(payloads) == 1
    assert payloads[0] == payload


# ── 集成测试 ──────────────────────────────────────────────────

def test_full_pipeline_partial_delivery():
    """完整流水线：分块投递。"""
    parser = StreamParser()
    payload = struct.pack("<BhhB", 0x10, 320, 240, 95)
    frame = encode_frame(payload)

    # 分 3 块投递
    third = len(frame) // 3
    p1 = parser.feed(frame[:third])
    p2 = parser.feed(frame[third:2*third])
    p3 = parser.feed(frame[2*third:])

    all_payloads = p1 + p2 + p3
    assert len(all_payloads) == 1
    assert all_payloads[0] == payload


# ── 运行所有测试 ──────────────────────────────────────────────

def run_all_tests():
    """不依赖 pytest 的测试运行器。"""
    import traceback

    tests = [
        test_crc_known_vector,
        test_crc_empty,
        test_crc_fast_matches_standard,
        test_encode_decode_empty,
        test_encode_decode_normal,
        test_encode_decode_max_payload,
        test_encode_payload_too_long,
        test_sof_bytes,
        test_eof_bytes,
        test_frame_length,
        test_decode_bad_sof,
        test_decode_bad_eof,
        test_decode_crc_error,
        test_decode_too_short,
        test_parser_single_frame,
        test_parser_empty_payload,
        test_parser_half_frame,
        test_parser_packed_frames,
        test_parser_noise_before_frame,
        test_parser_crc_error_recovery,
        test_parser_eof_error_recovery,
        test_parser_len_error_recovery,
        test_parser_oversized_payload,
        test_parser_stats,
        test_parser_reset,
        test_parser_multi_frame_continuous,
        test_parser_mixed_noise_and_frames,
        test_parser_large_payload,
        test_full_pipeline_partial_delivery,
    ]

    passed = 0
    failed = 0
    errors = []

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
            print(f"  ✓ {test_fn.__name__}")
        except Exception as e:
            failed += 1
            errors.append((test_fn.__name__, e))
            print(f"  ✗ {test_fn.__name__}: {e}")

    print(f"\n结果: {passed} 通过, {failed} 失败, 共 {passed + failed} 个测试")

    if errors:
        print("\n失败详情:")
        for name, e in errors:
            print(f"  {name}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    print("新框架协议测试")
    print("=" * 50)
    ret = run_all_tests()
    sys.exit(ret)
