from .protocol import DEFAULT_MAX_PAYLOAD, StreamParser, encode_frame


class SerialLink:
    def __init__(self, port: str, baud: int = 115200, timeout: float = 0.01,
                 max_payload: int = DEFAULT_MAX_PAYLOAD):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.max_payload = max_payload
        self._serial = None
        self._parser = StreamParser(max_payload_len=max_payload)

    def open(self):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("pyserial is not installed") from exc
        self._serial = serial.Serial(
            self.port, self.baud, timeout=self.timeout, write_timeout=1.0)
        return self

    def close(self):
        if self._serial and self._serial.is_open:
            self._serial.close()
        self._serial = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    @property
    def is_open(self):
        return self._serial is not None and self._serial.is_open

    def send_payload(self, payload: bytes):
        if not self.is_open:
            raise RuntimeError("serial port is not open")
        self._serial.write(encode_frame(payload, self.max_payload))

    def send_raw(self, payload: bytes):
        if not self.is_open:
            raise RuntimeError("serial port is not open")
        self._serial.write(payload)

    def send_sequenced(self, payload: bytes):
        """Send payload with sequence number (uses SequencedEncoder)."""
        if not self.is_open:
            raise RuntimeError("serial port is not open")
        if not hasattr(self, '_seq_encoder'):
            from .protocol import SequencedEncoder
            self._seq_encoder = SequencedEncoder(self.max_payload)
        self._serial.write(self._seq_encoder.encode(payload))

    def read_payloads(self):
        if not self.is_open:
            return []
        waiting = self._serial.in_waiting
        data = self._serial.read(waiting if waiting else 1)
        return self._parser.feed(data) if data else []
