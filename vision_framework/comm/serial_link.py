"""
串口通信高层接口。

支持 Linux/Jetson/Q6A 串口设备：
  /dev/ttyUSB*, /dev/ttyACM*, /dev/ttyTHS*, /dev/ttyS*, /dev/ttyHS*

用法：
    from vision_framework.comm import SerialLink

    with SerialLink("/dev/ttyUSB0", 115200) as link:
        # 发送自定义 payload
        link.send_payload(b"\\x10\\x00\\x00...")

        # 接收 payload（协议层不解释内容）
        payloads = link.read_payloads()
        for payload in payloads:
            用户自行解析 payload
"""

import time
import serial as pyserial

from vision_framework.comm.protocol import (
    encode_frame, StreamParser, DEFAULT_MAX_PAYLOAD,
    crc16_ccitt_false,
)
from typing import Callable, List


class SerialLink:
    """双向串口通信链路。

    协议层只负责帧壳编解码，不定义 payload 语义。
    用户通过 send_payload / read_payloads 收发自定义 payload。

    Args:
        port:           串口设备路径（如 "/dev/ttyUSB0"）
        baud:           波特率（默认 115200）
        timeout:        读超时秒数（默认 0.01）
        max_payload:    最大 payload 长度（默认 1024）
        crc_func:       CRC 函数（默认 CRC-16/CCITT-FALSE）
    """

    def __init__(self, port: str, baud: int = 115200, timeout: float = 0.01,
                 max_payload: int = DEFAULT_MAX_PAYLOAD,
                 crc_func: Callable[[bytes], int] = crc16_ccitt_false):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser = None
        self._parser = StreamParser(
            max_payload_len=max_payload, crc_func=crc_func)
        self._crc_func = crc_func
        self._max_payload = max_payload
        self._tx_count = 0

    def open(self):
        """打开串口。"""
        try:
            self._ser = pyserial.Serial(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout,
                write_timeout=1.0,
            )
        except pyserial.SerialException as e:
            raise ConnectionError(
                f"无法打开 {self.port} @ {self.baud}: {e}") from e

    def close(self):
        """关闭串口。"""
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
        """返回解析器统计信息。"""
        return self._parser.stats

    @property
    def tx_count(self) -> int:
        """已发送帧数。"""
        return self._tx_count

    # ── 核心收发接口 ────────────────────────────────────────────

    def send_payload(self, payload: bytes) -> None:
        """发送一个自定义 payload。

        协议层自动添加帧头、长度、CRC、帧尾。
        payload 内容由用户自行定义。

        Args:
            payload: 用户自定义字节串。

        Raises:
            ConnectionError: 串口未打开或写入失败。
        """
        if not self.is_open:
            raise ConnectionError("串口未打开")

        frame = encode_frame(
            payload,
            max_payload_len=self._max_payload,
            crc_func=self._crc_func)

        try:
            self._ser.write(frame)
            self._tx_count += 1
        except pyserial.SerialException as e:
            raise ConnectionError(f"串口写入失败: {e}") from e

    def read_payloads(self) -> List[bytes]:
        """读取所有可用数据，返回解码后的 payload 列列。

        协议层只返回原始 payload 字节，不解释内容。
        用户拿到 payload 后自行解码。

        Returns:
            payload 列表（可能为空）。
        """
        if not self.is_open:
            return []

        try:
            waiting = self._ser.in_waiting
            if waiting > 0:
                data = self._ser.read(waiting)
            else:
                data = self._ser.read(1)  # 阻塞读取（受 timeout 控制）
        except pyserial.SerialException:
            return []

        if not data:
            return []

        return self._parser.feed(data)

    # ── Legacy 兼容接口（标注为旧版，不推荐新项目使用）──────────

    def send_packet(self, msg_id: int, payload: bytes = b"", flags: int = 0) -> int:
        """[LEGACY] 旧版发包接口，兼容 comm/ 模块格式。

        新项目请使用 send_payload()。
        此方法将 msg_id/seq/flags 包装到 payload 中，
        使用新帧壳发送，接收端需要用旧 comm/ 模块解码。
        """
        import struct
        # 旧格式: VERSION(1) + MSG_ID(1) + SEQ(2) + FLAGS(1) + 实际payload
        seq = self._tx_count & 0xFFFF
        header = struct.pack('<BBHB', 0x01, msg_id, seq, flags)
        wrapped_payload = header + payload
        self.send_payload(wrapped_payload)
        return seq

    def send_heartbeat(self, status: int = 0) -> None:
        """[LEGACY] 发送心跳。新项目请自行定义 payload。"""
        uptime_ms = int(time.monotonic() * 1000) & 0xFFFFFFFF
        import struct
        payload = struct.pack('<IB', uptime_ms, status)
        self.send_payload(payload)

    def send_debug_text(self, text: str) -> None:
        """发送调试文本（payload 为 UTF-8 编码的文本）。"""
        self.send_payload(text.encode('utf-8'))
