"""
Serial link: high-level send/receive over serial port.

Supports Linux/Jetson/Q6A serial devices:
  /dev/ttyUSB*, /dev/ttyACM*, /dev/ttyTHS*, /dev/ttyS*, /dev/ttyHS*

Usage:
    with SerialLink("/dev/ttyUSB0", 115200) as link:
        link.send_vision_target(1, 0, 320.0, 240.0, 10.0, -5.0, 0.95)
        packets = link.read_packets()
"""

import time
import serial as pyserial

from comm.protocol import encode_packet, StreamParser, Packet, DEFAULT_MAX_PAYLOAD
from comm.messages import (
    MSG_HEARTBEAT, MSG_PING, MSG_PONG,
    MSG_VISION_TARGET, MSG_VISION_TARGET_EXT,
    MSG_DEBUG_TEXT,
    pack_heartbeat, pack_ping, pack_pong,
    pack_vision_target, pack_vision_target_ext,
    pack_debug_text,
)


class SerialLink:
    """Bidirectional serial communication link.

    Args:
        port:     serial device path (e.g. "/dev/ttyUSB0")
        baud:     baud rate (default 115200)
        timeout:  read timeout in seconds (default 0.01)
        max_payload: max payload length for parser (default 512)
    """

    def __init__(self, port: str, baud: int = 115200, timeout: float = 0.01,
                 max_payload: int = DEFAULT_MAX_PAYLOAD):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser = None
        self._seq = 0
        self._parser = StreamParser(max_payload_len=max_payload)

    def open(self):
        """Open the serial port."""
        try:
            self._ser = pyserial.Serial(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout,
                write_timeout=1.0,
            )
        except pyserial.SerialException as e:
            raise ConnectionError(
                f"Cannot open {self.port} @ {self.baud}: {e}") from e

    def close(self):
        """Close the serial port."""
        if self._ser and self._ser.is_open:
            self._ser.close()
        self._ser = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @property
    def is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open

    @property
    def stats(self):
        """Return parser statistics."""
        return self._parser.stats

    def _next_seq(self) -> int:
        """Get next sequence number (0..65535 cycle)."""
        seq = self._seq
        self._seq = (self._seq + 1) & 0xFFFF
        return seq

    def send_packet(self, msg_id: int, payload: bytes = b"", flags: int = 0) -> int:
        """Encode and send a packet.

        Args:
            msg_id:  message type
            payload: payload bytes
            flags:   flags byte

        Returns:
            Sequence number used.

        Raises:
            ConnectionError: if port not open or write fails.
        """
        if not self.is_open:
            raise ConnectionError("Serial port not open")

        seq = self._next_seq()
        frame = encode_packet(msg_id, seq, payload, flags)

        try:
            self._ser.write(frame)
        except pyserial.SerialException as e:
            raise ConnectionError(f"Serial write failed: {e}") from e

        return seq

    def read_packets(self) -> list:
        """Read all available data and return decoded packets.

        Returns:
            List of Packet objects (may be empty).
        """
        if not self.is_open:
            return []

        try:
            # Read whatever is available
            waiting = self._ser.in_waiting
            if waiting > 0:
                data = self._ser.read(waiting)
            else:
                data = self._ser.read(1)  # blocking read with timeout
        except pyserial.SerialException:
            return []

        if not data:
            return []

        return self._parser.feed(data)

    # ------------------------------------------------------------------
    # Convenience send methods
    # ------------------------------------------------------------------

    def send_heartbeat(self, status: int = 0) -> int:
        """Send HEARTBEAT message."""
        uptime_ms = int(time.monotonic() * 1000) & 0xFFFFFFFF
        return self.send_packet(MSG_HEARTBEAT, pack_heartbeat(uptime_ms, status))

    def send_ping(self) -> int:
        """Send PING message with current timestamp."""
        ts = int(time.monotonic() * 1000) & 0xFFFFFFFF
        return self.send_packet(MSG_PING, pack_ping(ts))

    def send_pong(self, timestamp_ms: int) -> int:
        """Send PONG message (echo back timestamp)."""
        return self.send_packet(MSG_PONG, pack_pong(timestamp_ms))

    def send_vision_target(self, status: int, target_id: int,
                           cx: float, cy: float,
                           err_x: float, err_y: float,
                           confidence: float) -> int:
        """Send VISION_TARGET message."""
        payload = pack_vision_target(status, target_id, cx, cy, err_x, err_y, confidence)
        return self.send_packet(MSG_VISION_TARGET, payload)

    def send_vision_target_ext(self, status: int, target_id: int, class_id: int,
                               cx: float, cy: float,
                               err_x: float, err_y: float,
                               yaw_error_deg: float, pitch_error_deg: float,
                               confidence: float,
                               bbox_x1: float, bbox_y1: float,
                               bbox_x2: float, bbox_y2: float) -> int:
        """Send VISION_TARGET_EXT message."""
        payload = pack_vision_target_ext(
            status, target_id, class_id,
            cx, cy, err_x, err_y,
            yaw_error_deg, pitch_error_deg, confidence,
            bbox_x1, bbox_y1, bbox_x2, bbox_y2)
        return self.send_packet(MSG_VISION_TARGET_EXT, payload)

    def send_debug_text(self, text: str) -> int:
        """Send DEBUG_TEXT message."""
        return self.send_packet(MSG_DEBUG_TEXT, pack_debug_text(text))
