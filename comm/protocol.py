"""
Binary frame protocol: encode, decode, and stream parsing.

Frame format (all multi-byte values little-endian):
  SOF1      1 byte   0xAA
  SOF2      1 byte   0x55
  VERSION   1 byte   0x01
  MSG_ID    1 byte   message type
  SEQ       2 bytes  uint16 LE, auto-increment sequence number
  FLAGS     1 byte   flags (currently 0)
  LEN       2 bytes  uint16 LE, payload length
  PAYLOAD   N bytes  (0..max_payload_len)
  CRC16     2 bytes  uint16 LE, CRC-16/CCITT-FALSE over VERSION..PAYLOAD
"""

import struct
from dataclasses import dataclass, field
from typing import List

from comm.crc16 import crc16_ccitt_false

# Constants
SOF1 = 0xAA
SOF2 = 0x55
VERSION = 0x01
HEADER_SIZE = 9      # SOF1 + SOF2 + VER + MSG_ID + SEQ + FLAGS + LEN
CRC_SIZE = 2
MIN_FRAME_SIZE = HEADER_SIZE + CRC_SIZE  # 11 bytes (empty payload)
DEFAULT_MAX_PAYLOAD = 512


@dataclass
class Packet:
    """A decoded protocol packet."""
    version: int = VERSION
    msg_id: int = 0
    seq: int = 0
    flags: int = 0
    payload: bytes = b""


def encode_packet(msg_id: int, seq: int, payload: bytes = b"", flags: int = 0) -> bytes:
    """Encode a packet to bytes.

    Args:
        msg_id:  message type (0x00..0xFF)
        seq:     sequence number (0..65535)
        payload: payload bytes (0..65535)
        flags:   flags byte

    Returns:
        Complete frame bytes ready to send.
    """
    if len(payload) > 0xFFFF:
        raise ValueError(f"Payload too large: {len(payload)} > 65535")

    # Header (without SOF)
    # VERSION(1) + MSG_ID(1) + SEQ(2) + FLAGS(1) + LEN(2) = 7 bytes
    header_body = struct.pack('<BBHBB',
                              VERSION,
                              msg_id,
                              seq & 0xFFFF,
                              flags,
                              0)  # placeholder for LEN
    # Re-pack with actual LEN
    header_body = struct.pack('<BBHBH',
                              VERSION,
                              msg_id,
                              seq & 0xFFFF,
                              flags,
                              len(payload))

    # CRC over VERSION..PAYLOAD (7 bytes header_body + payload)
    crc_data = header_body + payload
    crc = crc16_ccitt_false(crc_data)

    # Full frame: SOF + header_body + payload + CRC
    frame = struct.pack('BB', SOF1, SOF2) + header_body + payload + struct.pack('<H', crc)
    return frame


def decode_packet(frame: bytes) -> Packet:
    """Decode a complete frame (without SOF verification done by caller).

    Args:
        frame: complete frame bytes INCLUDING SOF.

    Returns:
        Packet object.

    Raises:
        ValueError: if frame is too short, has bad SOF, or CRC mismatch.
    """
    if len(frame) < MIN_FRAME_SIZE:
        raise ValueError(f"Frame too short: {len(frame)} < {MIN_FRAME_SIZE}")

    if frame[0] != SOF1 or frame[1] != SOF2:
        raise ValueError(f"Bad SOF: 0x{frame[0]:02X} 0x{frame[1]:02X}")

    # Parse header
    version, msg_id, seq, flags, length = struct.unpack_from('<BBHBH', frame, 2)

    if length > DEFAULT_MAX_PAYLOAD:
        raise ValueError(f"Payload length {length} > max {DEFAULT_MAX_PAYLOAD}")

    expected_len = HEADER_SIZE + length + CRC_SIZE
    if len(frame) < expected_len:
        raise ValueError(f"Frame truncated: have {len(frame)}, need {expected_len}")

    payload = frame[HEADER_SIZE:HEADER_SIZE + length]

    # CRC check: over VERSION..PAYLOAD (bytes 2..HEADER_SIZE+length)
    crc_received = struct.unpack_from('<H', frame, HEADER_SIZE + length)[0]
    crc_computed = crc16_ccitt_false(frame[2:HEADER_SIZE + length])

    if crc_received != crc_computed:
        raise ValueError(
            f"CRC mismatch: received 0x{crc_received:04X}, computed 0x{crc_computed:04X}")

    return Packet(
        version=version,
        msg_id=msg_id,
        seq=seq,
        flags=flags,
        payload=payload,
    )


@dataclass
class ParserStats:
    """Stream parser statistics."""
    rx_bytes: int = 0
    rx_frames: int = 0
    crc_errors: int = 0
    sync_losses: int = 0
    dropped_frames: int = 0
    last_seq: int = -1
    _window_start: float = 0.0
    _window_frames: int = 0
    fps: float = 0.0

    def tick_frame(self, seq: int):
        """Record a successfully parsed frame."""
        import time
        self.rx_frames += 1
        self._window_frames += 1
        self.last_seq = seq

        now = time.monotonic()
        if self._window_start == 0.0:
            self._window_start = now
        elapsed = now - self._window_start
        if elapsed >= 1.0:
            self.fps = round(self._window_frames / elapsed, 1)
            self._window_start = now
            self._window_frames = 0


class StreamParser:
    """Stateful binary stream parser.

    Handles:
      - Half-frames (waits for more data)
      - Packed frames (parses multiple frames from one chunk)
      - Noise bytes (skips until SOF found)
      - CRC errors (discards and re-syncs)
      - Oversized payloads (discards)

    Usage:
        parser = StreamParser()
        for chunk in serial_read_loop():
            packets = parser.feed(chunk)
            for pkt in packets:
                process(pkt)
    """

    def __init__(self, max_payload_len: int = DEFAULT_MAX_PAYLOAD):
        self.max_payload_len = max_payload_len
        self._buf = bytearray()
        self.stats = ParserStats()

    def reset(self):
        """Clear internal buffer and reset stats."""
        self._buf.clear()
        self.stats = ParserStats()

    def feed(self, data: bytes) -> List[Packet]:
        """Feed raw bytes, return all complete packets found.

        Args:
            data: raw bytes from serial port.

        Returns:
            List of successfully decoded Packets (may be empty).
        """
        self._buf.extend(data)
        self.stats.rx_bytes += len(data)
        packets = []

        while True:
            pkt = self._try_parse_one()
            if pkt is None:
                break
            packets.append(pkt)

        return packets

    def _try_parse_one(self) -> Packet | None:
        """Try to parse one complete frame from the buffer.

        Returns Packet if successful, None if not enough data or error.
        Removes consumed bytes from buffer.

        On CRC/decode errors, skips past the current SOF and retries
        so that packed frames after a corrupted frame are still found.
        """
        while True:
            # Find SOF
            sof_idx = self._find_sof()
            if sof_idx < 0:
                # No SOF found; discard everything except last byte
                # (it could be the first byte of a SOF)
                if len(self._buf) > 1:
                    discarded = len(self._buf) - 1
                    self.stats.sync_losses += 1
                    del self._buf[:discarded]
                return None

            # Discard bytes before SOF
            if sof_idx > 0:
                self.stats.sync_losses += 1
                del self._buf[:sof_idx]

            # Need at least MIN_FRAME_SIZE bytes
            if len(self._buf) < MIN_FRAME_SIZE:
                return None

            # Read LEN field (offset 2+5 = 7, 2 bytes LE)
            length = struct.unpack_from('<H', self._buf, 7)[0]

            # Sanity check payload length
            if length > self.max_payload_len:
                # This is not a valid frame; skip past this SOF
                self.stats.dropped_frames += 1
                del self._buf[:2]  # skip SOF1, try to re-sync
                continue

            # Total frame length
            frame_len = HEADER_SIZE + length + CRC_SIZE
            if len(self._buf) < frame_len:
                # Half-frame: wait for more data
                return None

            # Extract complete frame
            frame = bytes(self._buf[:frame_len])

            # Try to decode
            try:
                pkt = decode_packet(frame)
            except ValueError:
                # CRC error or other decode failure; skip past this SOF
                self.stats.crc_errors += 1
                del self._buf[:2]
                continue

            # Success: remove consumed bytes
            del self._buf[:frame_len]
            self.stats.tick_frame(pkt.seq)
            return pkt

    def _find_sof(self) -> int:
        """Find index of SOF1+SOF2 in buffer, or -1."""
        buf = self._buf
        for i in range(len(buf) - 1):
            if buf[i] == SOF1 and buf[i + 1] == SOF2:
                return i
        return -1
