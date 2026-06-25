from dataclasses import dataclass

from .crc16 import crc16_ccitt_false

SOF = b"\xA5\x5A"
EOF = b"\x0D\x0A"
DEFAULT_MAX_PAYLOAD = 1024


def encode_frame(payload: bytes, max_payload_len=DEFAULT_MAX_PAYLOAD,
                 crc_func=crc16_ccitt_false) -> bytes:
    if len(payload) > max_payload_len:
        raise ValueError("payload too large")
    length = len(payload).to_bytes(2, "little")
    crc = crc_func(length + payload).to_bytes(2, "little")
    return SOF + length + payload + crc + EOF


@dataclass
class ParserStats:
    frames: int = 0
    crc_errors: int = 0
    drops: int = 0


class StreamParser:
    def __init__(self, max_payload_len=DEFAULT_MAX_PAYLOAD,
                 crc_func=crc16_ccitt_false):
        self.max_payload_len = max_payload_len
        self.crc_func = crc_func
        self.buf = bytearray()
        self.stats = ParserStats()

    def feed(self, data: bytes):
        self.buf.extend(data)
        out = []
        while True:
            start = self.buf.find(SOF)
            if start < 0:
                self.stats.drops += len(self.buf)
                self.buf.clear()
                break
            if start:
                self.stats.drops += start
                del self.buf[:start]
            if len(self.buf) < 6:
                break
            length = int.from_bytes(self.buf[2:4], "little")
            if length > self.max_payload_len:
                del self.buf[:2]
                self.stats.drops += 2
                continue
            frame_len = 2 + 2 + length + 2 + 2
            if len(self.buf) < frame_len:
                break
            frame = bytes(self.buf[:frame_len])
            del self.buf[:frame_len]
            if frame[-2:] != EOF:
                self.stats.drops += frame_len
                continue
            payload = frame[4:4 + length]
            got_crc = int.from_bytes(frame[4 + length:6 + length], "little")
            if got_crc != self.crc_func(frame[2:4] + payload):
                self.stats.crc_errors += 1
                continue
            self.stats.frames += 1
            out.append(payload)
        return out


# --- Enhanced protocol with sequence numbers ---

class SequencedEncoder:
    """Encoder that adds a sequence number to each frame.

    Sequence number is packed as the first 2 bytes of payload (little-endian),
    followed by the actual payload.  This is backward-compatible: receivers
    that don't expect sequence numbers will see them as part of the payload.

    Usage:
        encoder = SequencedEncoder()
        frame = encoder.encode(actual_payload)
    """

    def __init__(self, max_payload: int = DEFAULT_MAX_PAYLOAD):
        self.max_payload = max_payload
        self._seq = 0

    def encode(self, payload: bytes) -> bytes:
        """Encode payload with sequence number prepended."""
        seq_bytes = self._seq.to_bytes(2, "little")
        combined = seq_bytes + payload
        self._seq = (self._seq + 1) & 0xFFFF
        return encode_frame(combined, self.max_payload)

    @property
    def current_seq(self) -> int:
        return self._seq


class ResilientParser(StreamParser):
    """StreamParser with enhanced error recovery.

    Additional features:
    - Auto-resync after N consecutive CRC errors (discard partial buffer)
    - Error statistics with last-N window for rate monitoring
    - Graceful handling of stream corruption
    """

    def __init__(self, max_payload_len=DEFAULT_MAX_PAYLOAD,
                 crc_func=crc16_ccitt_false,
                 max_consecutive_errors=5):
        super().__init__(max_payload_len, crc_func)
        self.max_consecutive_errors = max_consecutive_errors
        self._consecutive_crc_errors = 0
        self._resync_count = 0
        self._error_window = []  # (timestamp, error_type)

    def feed(self, data: bytes):
        """Feed data with auto-resync on persistent errors."""
        import time as _time
        self.buf.extend(data)
        out = []
        now = _time.monotonic()

        while True:
            start = self.buf.find(SOF)
            if start < 0:
                self.stats.drops += len(self.buf)
                self.buf.clear()
                break
            if start:
                self.stats.drops += start
                del self.buf[:start]
            if len(self.buf) < 6:
                break
            length = int.from_bytes(self.buf[2:4], "little")
            if length > self.max_payload_len:
                del self.buf[:2]
                self.stats.drops += 2
                self._consecutive_crc_errors += 1
                self._error_window.append((now, "oversized"))
                continue
            frame_len = 2 + 2 + length + 2 + 2
            if len(self.buf) < frame_len:
                break
            frame = bytes(self.buf[:frame_len])
            del self.buf[:frame_len]
            if frame[-2:] != EOF:
                self.stats.drops += frame_len
                self._consecutive_crc_errors += 1
                self._error_window.append((now, "bad_eof"))
                self._maybe_resync()
                continue
            payload = frame[4:4 + length]
            got_crc = int.from_bytes(frame[4 + length:6 + length], "little")
            if got_crc != self.crc_func(frame[2:4] + payload):
                self.stats.crc_errors += 1
                self._consecutive_crc_errors += 1
                self._error_window.append((now, "crc"))
                self._maybe_resync()
                continue
            # Success
            self._consecutive_crc_errors = 0
            self.stats.frames += 1
            out.append(payload)

        # Trim error window
        self._error_window = [(t, e) for t, e in self._error_window
                              if now - t < 10.0]
        return out

    def _maybe_resync(self):
        """If too many consecutive CRC errors, discard partial buffer."""
        if self._consecutive_crc_errors >= self.max_consecutive_errors:
            self._resync_count += 1
            self.buf.clear()
            self._consecutive_crc_errors = 0

    @property
    def error_rate(self) -> float:
        """Error rate over the last 10 seconds."""
        if not self._error_window:
            return 0.0
        return len(self._error_window) / max(1, self.stats.frames + len(self._error_window))

    @property
    def resync_count(self) -> int:
        return self._resync_count
