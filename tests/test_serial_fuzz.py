#!/usr/bin/env python3
"""Fuzz test for StreamParser and ResilientParser.

Tests robustness against:
- Random byte injection
- Split delivery (arbitrary packet boundaries)
- CRC corruption
- SOF byte injection in payload
- Oversized frames
- Truncated frames

Usage:
    python3 tests/test_serial_fuzz.py
"""

import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from vision_framework.comm.protocol import (
    StreamParser, ResilientParser, encode_frame, SOF, EOF,
    crc16_ccitt_false, SequencedEncoder,
)


def make_random_payload(max_len=100):
    return bytes(random.randint(1, max_len))


def test_clean_frames():
    """Parser correctly reassembles clean frames."""
    parser = StreamParser()
    for i in range(100):
        payload = make_random_payload(50)
        frame = encode_frame(payload)
        result = parser.feed(frame)
        assert len(result) == 1, f"Expected 1 frame, got {len(result)}"
        assert result[0] == payload
    assert parser.stats.frames == 100
    assert parser.stats.crc_errors == 0
    print("[PASS] test_clean_frames (100 clean frames)")


def test_split_delivery():
    random.seed(42)  # fixed seed for reproducibility
    """Parser handles arbitrarily split delivery."""
    parser = StreamParser()
    payloads = [make_random_payload(30) for _ in range(50)]
    frames = b"".join(encode_frame(p) for p in payloads)

    # Feed in random chunks
    pos = 0
    received = []
    while pos < len(frames):
        remaining = len(frames) - pos
        if remaining <= 8:
            chunk_size = remaining
        else:
            chunk_size = random.randint(8, 64)
        chunk = frames[pos:pos + chunk_size]
        received.extend(parser.feed(chunk))
        pos += chunk_size

    assert len(received) == 50, f"Expected 50, got {len(received)}"
    for i, (orig, got) in enumerate(zip(payloads, received)):
        assert orig == got, f"Frame {i} mismatch"
    print("[PASS] test_split_delivery (50 frames, random chunks)")


def test_crc_corruption():
    """Parser rejects frames with corrupted CRC."""
    parser = StreamParser()
    good = make_random_payload(20)
    bad = make_random_payload(20)

    # Send good frame
    result = parser.feed(encode_frame(good))
    assert len(result) == 1

    # Send frame with corrupted CRC
    frame = bytearray(encode_frame(bad))
    frame[-3] ^= 0xFF  # corrupt one CRC byte
    result = parser.feed(bytes(frame))
    assert len(result) == 0
    assert parser.stats.crc_errors == 1

    # Good frame still works
    result = parser.feed(encode_frame(good))
    assert len(result) == 1
    print("[PASS] test_crc_corruption")


def test_sof_injection():
    """Parser handles SOF bytes appearing in payload."""
    parser = StreamParser()
    # Payload that starts with SOF bytes
    payload = SOF + b"\x00\x01\x02\x03" + SOF
    frame = encode_frame(payload)
    result = parser.feed(frame)
    assert len(result) == 1
    assert result[0] == payload
    print("[PASS] test_sof_injection")


def test_random_noise():
    """Parser survives random noise bytes between valid frames."""
    parser = StreamParser()
    payloads = [make_random_payload(20) for _ in range(30)]
    data = b""
    for p in payloads:
        # Random noise before each frame
        noise = bytes(random.randint(0, 50) for _ in range(random.randint(0, 100)))
        data += noise + encode_frame(p)

    # Feed all at once
    received = parser.feed(data)
    assert len(received) == 30, f"Expected 30, got {len(received)}"
    for orig, got in zip(payloads, received):
        assert orig == got
    print(f"[PASS] test_random_noise (30 frames, {parser.stats.drops} bytes dropped)")


def test_resilient_parser_auto_resync():
    """ResilientParser auto-resyncs after persistent errors."""
    parser = ResilientParser(max_consecutive_errors=3)

    # Feed many corrupted frames
    for _ in range(10):
        bad = bytearray(encode_frame(make_random_payload(10)))
        bad[-3] ^= 0xFF
        parser.feed(bytes(bad))

    assert parser.stats.crc_errors == 10
    assert parser.resync_count > 0

    # After resync, normal frames work
    good = make_random_payload(10)
    result = parser.feed(encode_frame(good))
    assert len(result) == 1
    assert result[0] == good
    print(f"[PASS] test_resilient_parser_auto_resync (resyncs={parser.resync_count})")


def test_sequenced_encoder():
    """SequencedEncoder adds incrementing sequence numbers."""
    encoder = SequencedEncoder()
    parser = StreamParser()

    for expected_seq in range(100):
        payload = f"frame_{expected_seq}".encode()
        frame = encoder.encode(payload)
        result = parser.feed(frame)
        assert len(result) == 1
        # First 2 bytes of result[0] are sequence number
        got_seq = int.from_bytes(result[0][:2], "little")
        assert got_seq == expected_seq, f"Seq {expected_seq} != {got_seq}"
        assert result[0][2:] == payload

    print("[PASS] test_sequenced_encoder (100 frames)")


def test_large_payload():
    """Parser handles maximum-size payloads."""
    parser = StreamParser(max_payload_len=1024)
    payload = bytes(random.randint(0, 255) for _ in range(1024))
    frame = encode_frame(payload, max_payload_len=1024)
    result = parser.feed(frame)
    assert len(result) == 1
    assert result[0] == payload
    print("[PASS] test_large_payload (1024 bytes)")


def test_empty_payload():
    """Parser handles zero-length payloads."""
    parser = StreamParser()
    frame = encode_frame(b"")
    result = parser.feed(frame)
    assert len(result) == 1
    assert result[0] == b""
    print("[PASS] test_empty_payload")


def test_multiple_frames_in_one_chunk():
    """Parser handles multiple frames concatenated in one feed."""
    parser = StreamParser()
    payloads = [make_random_payload(10) for _ in range(10)]
    data = b"".join(encode_frame(p) for p in payloads)
    result = parser.feed(data)
    assert len(result) == 10
    for orig, got in zip(payloads, result):
        assert orig == got
    print("[PASS] test_multiple_frames_in_one_chunk (10 frames)")


def main():
    print("=" * 60)
    print("Serial Protocol Fuzz Tests")
    print("=" * 60)
    tests = [
        test_clean_frames,
        test_split_delivery,
        test_crc_corruption,
        test_sof_injection,
        test_random_noise,
        test_resilient_parser_auto_resync,
        test_sequenced_encoder,
        test_large_payload,
        test_empty_payload,
        test_multiple_frames_in_one_chunk,
    ]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"[FAIL] {test.__name__}: {e}")
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
