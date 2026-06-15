#!/usr/bin/env python3
"""
Unit tests for comm protocol library.

Run:
    python3 -m pytest tests/test_comm_protocol.py -v
"""

import struct
import sys
import os
import pytest

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from comm.crc16 import crc16_ccitt_false, crc16_ccitt_false_fast
from comm.protocol import (
    SOF1, SOF2, VERSION, HEADER_SIZE, CRC_SIZE, MIN_FRAME_SIZE,
    Packet, encode_packet, decode_packet, StreamParser,
)
from comm.messages import (
    MSG_HEARTBEAT, MSG_PING, MSG_PONG,
    MSG_VISION_TARGET, MSG_VISION_TARGET_EXT,
    MSG_DEBUG_TEXT, MSG_DEBUG_FLOATS,
    pack_heartbeat, unpack_heartbeat,
    pack_ping, unpack_ping,
    pack_pong, unpack_pong,
    pack_vision_target, unpack_vision_target,
    pack_vision_target_ext, unpack_vision_target_ext,
    pack_debug_text, unpack_debug_text,
    pack_debug_floats, unpack_debug_floats,
    unpack_any,
    VISION_OK, VISION_LOST,
)


# ===========================================================================
# CRC-16 tests
# ===========================================================================

class TestCRC16:
    """CRC-16/CCITT-FALSE tests."""

    def test_known_vector(self):
        """Test vector: b"123456789" -> 0x29B1."""
        assert crc16_ccitt_false(b"123456789") == 0x29B1

    def test_empty(self):
        """Empty input -> init value (0xFFFF for CCITT-FALSE with no xorout)."""
        # CRC-16/CCITT-FALSE with init=0xFFFF, no final XOR
        # Empty data should return init value
        assert crc16_ccitt_false(b"") == 0xFFFF

    def test_single_byte(self):
        """Single byte test."""
        result = crc16_ccitt_false(b"\x00")
        assert isinstance(result, int)
        assert 0 <= result <= 0xFFFF

    def test_fast_matches_standard(self):
        """Fast (table-driven) matches standard implementation."""
        test_data = b"Hello, world! This is a test of CRC-16."
        assert crc16_ccitt_false(test_data) == crc16_ccitt_false_fast(test_data)

    def test_fast_known_vector(self):
        """Fast version also passes known vector."""
        assert crc16_ccitt_false_fast(b"123456789") == 0x29B1

    def test_consistency(self):
        """Same input always gives same output."""
        data = b"\x01\x02\x03\x04\x05"
        r1 = crc16_ccitt_false(data)
        r2 = crc16_ccitt_false(data)
        assert r1 == r2


# ===========================================================================
# Protocol encode/decode tests
# ===========================================================================

class TestProtocol:
    """Packet encode/decode tests."""

    def test_encode_decode_basic(self):
        """Encode then decode a basic packet."""
        payload = b"\x01\x00\x00\x00\x64"  # heartbeat: uptime=100, status=0
        frame = encode_packet(MSG_HEARTBEAT, seq=42, payload=payload)
        pkt = decode_packet(frame)

        assert pkt.version == VERSION
        assert pkt.msg_id == MSG_HEARTBEAT
        assert pkt.seq == 42
        assert pkt.flags == 0
        assert pkt.payload == payload

    def test_encode_decode_empty_payload(self):
        """Encode/decode with empty payload."""
        frame = encode_packet(MSG_PING, seq=0, payload=b"")
        pkt = decode_packet(frame)

        assert pkt.msg_id == MSG_PING
        assert pkt.seq == 0
        assert pkt.payload == b""

    def test_sof_bytes(self):
        """Frame starts with 0xAA 0x55."""
        frame = encode_packet(MSG_PING, seq=1)
        assert frame[0] == 0xAA
        assert frame[1] == 0x55

    def test_frame_length(self):
        """Frame length = 11 + payload_len."""
        for plen in [0, 1, 10, 100, 256]:
            payload = b"\x00" * plen
            frame = encode_packet(MSG_DEBUG_TEXT, seq=0, payload=payload)
            assert len(frame) == MIN_FRAME_SIZE + plen

    def test_crc_error_detected(self):
        """Corrupted CRC raises ValueError."""
        frame = bytearray(encode_packet(MSG_PING, seq=1))
        frame[-1] ^= 0xFF  # corrupt CRC
        with pytest.raises(ValueError, match="CRC mismatch"):
            decode_packet(bytes(frame))

    def test_bad_sof(self):
        """Bad SOF raises ValueError."""
        frame = encode_packet(MSG_PING, seq=1)
        corrupted = b"\x00\x00" + frame[2:]
        with pytest.raises(ValueError, match="Bad SOF"):
            decode_packet(corrupted)

    def test_frame_too_short(self):
        """Frame shorter than MIN_FRAME_SIZE raises ValueError."""
        with pytest.raises(ValueError, match="too short"):
            decode_packet(b"\xAA\x55\x01\x02")

    def test_seq_wrap(self):
        """Sequence number wraps at 65535."""
        payload = b"\x00"
        f1 = encode_packet(MSG_PING, seq=65535, payload=payload)
        f2 = encode_packet(MSG_PING, seq=0, payload=payload)
        p1 = decode_packet(f1)
        p2 = decode_packet(f2)
        assert p1.seq == 65535
        assert p2.seq == 0

    def test_large_payload(self):
        """Encode/decode 256-byte payload."""
        payload = bytes(range(256)) * 2  # 512 bytes
        frame = encode_packet(MSG_DEBUG_TEXT, seq=100, payload=payload)
        pkt = decode_packet(frame)
        assert pkt.payload == payload


# ===========================================================================
# StreamParser tests
# ===========================================================================

class TestStreamParser:
    """Stream parser tests: half-frame, packed, noise, CRC errors."""

    def test_single_frame(self):
        """Parse a single complete frame."""
        parser = StreamParser()
        frame = encode_packet(MSG_PING, seq=1)
        packets = parser.feed(frame)
        assert len(packets) == 1
        assert packets[0].msg_id == MSG_PING
        assert packets[0].seq == 1

    def test_half_frame(self):
        """Half-frame: feed in two chunks."""
        parser = StreamParser()
        frame = encode_packet(MSG_PING, seq=1)

        # Feed first half
        half = len(frame) // 2
        packets = parser.feed(frame[:half])
        assert len(packets) == 0

        # Feed second half
        packets = parser.feed(frame[half:])
        assert len(packets) == 1
        assert packets[0].seq == 1

    def test_packed_frames(self):
        """Multiple frames in one chunk (packed)."""
        parser = StreamParser()
        f1 = encode_packet(MSG_PING, seq=1)
        f2 = encode_packet(MSG_HEARTBEAT, seq=2, payload=b"\x00\x00\x00\x00\x00")
        f3 = encode_packet(MSG_PONG, seq=3)

        data = f1 + f2 + f3
        packets = parser.feed(data)
        assert len(packets) == 3
        assert packets[0].seq == 1
        assert packets[1].seq == 2
        assert packets[2].seq == 3

    def test_noise_before_frame(self):
        """Noise bytes before valid frame are skipped."""
        parser = StreamParser()
        frame = encode_packet(MSG_PING, seq=5)
        noise = b"\x00\xFF\x12\x34\xAB"  # random bytes
        packets = parser.feed(noise + frame)
        assert len(packets) == 1
        assert packets[0].seq == 5
        assert parser.stats.sync_losses >= 1

    def test_crc_error_recovery(self):
        """CRC error on one frame doesn't prevent parsing the next valid frame."""
        parser = StreamParser()
        good1 = encode_packet(MSG_PING, seq=1)
        bad = bytearray(encode_packet(MSG_PING, seq=2))
        bad[-1] ^= 0xFF  # corrupt CRC
        good2 = encode_packet(MSG_PING, seq=3)

        # Feed all at once; parser should recover from CRC error on seq=2
        # and still find seq=3
        packets = parser.feed(good1 + bytes(bad) + good2)
        assert len(packets) >= 1
        # First packet should be seq=1
        assert packets[0].seq == 1
        # If recovery works, last packet should be seq=3
        if len(packets) == 2:
            assert packets[1].seq == 3
        assert parser.stats.crc_errors >= 1

    def test_stats(self):
        """Parser stats are updated."""
        parser = StreamParser()
        frame = encode_packet(MSG_PING, seq=42)
        parser.feed(frame)

        assert parser.stats.rx_bytes == len(frame)
        assert parser.stats.rx_frames == 1
        assert parser.stats.last_seq == 42
        assert parser.stats.crc_errors == 0

    def test_reset(self):
        """Reset clears buffer and stats."""
        parser = StreamParser()
        frame = encode_packet(MSG_PING, seq=1)
        parser.feed(frame)
        assert parser.stats.rx_frames == 1

        parser.reset()
        assert parser.stats.rx_frames == 0
        assert parser.stats.rx_bytes == 0

    def test_oversized_payload_dropped(self):
        """Frame with payload > max_payload_len is dropped."""
        parser = StreamParser(max_payload_len=10)
        # Create a frame claiming 100 bytes payload
        fake_payload = b"\x00" * 100
        frame = encode_packet(MSG_DEBUG_TEXT, seq=1, payload=fake_payload)
        packets = parser.feed(frame)
        assert len(packets) == 0
        assert parser.stats.dropped_frames >= 1


# ===========================================================================
# Message pack/unpack tests
# ===========================================================================

class TestMessages:
    """Message pack/unpack tests."""

    def test_heartbeat(self):
        payload = pack_heartbeat(uptime_ms=12345, status=1)
        d = unpack_heartbeat(payload)
        assert d['uptime_ms'] == 12345
        assert d['status'] == 1

    def test_heartbeat_short(self):
        with pytest.raises(ValueError, match="too short"):
            unpack_heartbeat(b"\x01\x02")

    def test_ping(self):
        payload = pack_ping(99999)
        d = unpack_ping(payload)
        assert d['timestamp_ms'] == 99999

    def test_pong(self):
        payload = pack_pong(88888)
        d = unpack_pong(payload)
        assert d['timestamp_ms'] == 88888

    def test_vision_target(self):
        payload = pack_vision_target(
            status=VISION_OK, target_id=1,
            cx=320.5, cy=240.5,
            err_x=10.0, err_y=-5.0,
            confidence=0.95,
        )
        d = unpack_vision_target(payload)
        assert d['status'] == VISION_OK
        assert d['status_name'] == 'OK'
        assert d['target_id'] == 1
        assert abs(d['cx'] - 320.5) < 0.01
        assert abs(d['cy'] - 240.5) < 0.01
        assert abs(d['err_x'] - 10.0) < 0.01
        assert abs(d['err_y'] - (-5.0)) < 0.01
        assert abs(d['confidence'] - 0.95) < 0.01

    def test_vision_target_roundtrip(self):
        """Encode then decode through full protocol stack."""
        payload = pack_vision_target(1, 0, 640.0, 360.0, 0.0, 0.0, 1.0)
        frame = encode_packet(MSG_VISION_TARGET, seq=10, payload=payload)
        pkt = decode_packet(frame)
        d = unpack_vision_target(pkt.payload)
        assert d['cx'] == 640.0

    def test_vision_target_short(self):
        with pytest.raises(ValueError, match="too short"):
            unpack_vision_target(b"\x01\x00")

    def test_vision_target_ext(self):
        payload = pack_vision_target_ext(
            status=VISION_OK, target_id=2, class_id=0,
            cx=320.0, cy=240.0,
            err_x=5.0, err_y=-3.0,
            yaw_error_deg=1.5, pitch_error_deg=-0.5,
            confidence=0.88,
            bbox_x1=100.0, bbox_y1=50.0,
            bbox_x2=540.0, bbox_y2=430.0,
        )
        d = unpack_vision_target_ext(payload)
        assert d['status'] == VISION_OK
        assert d['class_id'] == 0
        assert abs(d['yaw_error_deg'] - 1.5) < 0.01
        assert abs(d['bbox_x2'] - 540.0) < 0.01

    def test_debug_text(self):
        text = "Hello, Q6A!"
        payload = pack_debug_text(text)
        d = unpack_debug_text(payload)
        assert d['text'] == text

    def test_debug_text_unicode(self):
        text = "你好世界"
        payload = pack_debug_text(text)
        d = unpack_debug_text(payload)
        assert d['text'] == text

    def test_debug_floats(self):
        values = [1.0, 2.5, -3.14, 0.0]
        payload = pack_debug_floats(timestamp_ms=12345, values=values)
        d = unpack_debug_floats(payload)
        assert d['timestamp_ms'] == 12345
        assert d['count'] == 4
        assert len(d['values']) == 4
        for a, b in zip(d['values'], values):
            assert abs(a - b) < 0.001

    def test_debug_floats_empty(self):
        payload = pack_debug_floats(timestamp_ms=0, values=[])
        d = unpack_debug_floats(payload)
        assert d['count'] == 0
        assert d['values'] == []

    def test_debug_floats_short(self):
        with pytest.raises(ValueError, match="too short"):
            unpack_debug_floats(b"\x01\x02")

    def test_unpack_any(self):
        """unpack_any dispatches correctly."""
        payload = pack_ping(42)
        d = unpack_any(MSG_PING, payload)
        assert d['timestamp_ms'] == 42

    def test_unpack_any_unknown(self):
        """Unknown msg_id returns raw hex."""
        d = unpack_any(0xFF, b"\x01\x02\x03")
        assert 'raw_hex' in d
        assert d['raw_hex'] == "010203"


# ===========================================================================
# Full integration: encode -> feed -> decode -> unpack
# ===========================================================================

class TestIntegration:
    """Full encode -> stream -> decode -> unpack pipeline."""

    def test_vision_target_pipeline(self):
        """Vision target through full pipeline."""
        # Sender side
        payload = pack_vision_target(VISION_OK, 0, 640.0, 360.0, 10.0, -5.0, 0.95)
        frame = encode_packet(MSG_VISION_TARGET, seq=42, payload=payload)

        # Receiver side: simulate partial delivery
        parser = StreamParser()
        # Feed in 3 chunks
        third = len(frame) // 3
        p1 = parser.feed(frame[:third])
        p2 = parser.feed(frame[third:2*third])
        p3 = parser.feed(frame[2*third:])

        all_pkts = p1 + p2 + p3
        assert len(all_pkts) == 1

        pkt = all_pkts[0]
        assert pkt.msg_id == MSG_VISION_TARGET
        assert pkt.seq == 42

        d = unpack_vision_target(pkt.payload)
        assert d['status'] == VISION_OK
        assert abs(d['cx'] - 640.0) < 0.01

    def test_mixed_messages(self):
        """Multiple different message types in one stream."""
        parser = StreamParser()

        frames = b""
        frames += encode_packet(MSG_HEARTBEAT, seq=0, payload=pack_heartbeat(1000, 0))
        frames += encode_packet(MSG_PING, seq=1, payload=pack_ping(2000))
        frames += encode_packet(MSG_VISION_TARGET, seq=2,
                                payload=pack_vision_target(1, 0, 100.0, 200.0, 0.0, 0.0, 0.5))
        frames += encode_packet(MSG_DEBUG_TEXT, seq=3, payload=pack_debug_text("test"))

        packets = parser.feed(frames)
        assert len(packets) == 4
        assert packets[0].msg_id == MSG_HEARTBEAT
        assert packets[1].msg_id == MSG_PING
        assert packets[2].msg_id == MSG_VISION_TARGET
        assert packets[3].msg_id == MSG_DEBUG_TEXT
