"""
通用二进制帧协议：编码、解码、流解析。

帧格式（所有多字节值均为小端序）：

  +--------+--------+----------------+--------+--------+
  | SOF    | LEN    | PAYLOAD        | CRC16  | EOF    |
  +--------+--------+----------------+--------+--------+
  | 2字节  | 2字节  | LEN 字节       | 2字节  | 2字节  |
  +--------+--------+----------------+--------+--------+

字段定义：
  SOF     : 帧头，固定 0xA5 0x5A
  LEN     : 内容长度，uint16 小端序，只表示 PAYLOAD 的字节数
  PAYLOAD : 用户自定义内容，协议层不解释
  CRC16   : CRC-16/CCITT-FALSE，计算范围为 LEN + PAYLOAD
  EOF     : 帧尾，固定 0x0D 0x0A

重要：本协议只规定"外层帧壳"，不规定"内容语义"。
      内容语义由具体比赛题目、上位机和下位机双方自行约定。
"""

import struct
from dataclasses import dataclass, field
from typing import List, Callable, Optional

from vision_framework.comm.crc16 import crc16_ccitt_false

# ── 常量 ──────────────────────────────────────────────────────────
SOF = b"\xA5\x5A"           # 帧头 2 字节
EOF = b"\x0D\x0A"           # 帧尾 2 字节
SOF_BYTE1 = 0xA5
SOF_BYTE2 = 0x5A
EOF_BYTE1 = 0x0D
EOF_BYTE2 = 0x0A

LEN_SIZE = 2                 # LEN 字段占 2 字节
CRC_SIZE = 2                 # CRC 字段占 2 字节
EOF_SIZE = 2                 # EOF 字段占 2 字节
OVERHEAD = LEN_SIZE + CRC_SIZE + EOF_SIZE   # 6 字节（不含 SOF）
MIN_FRAME_SIZE = 2 + OVERHEAD               # 8 字节（空 payload 的最小帧）
DEFAULT_MAX_PAYLOAD = 1024                  # 默认最大 payload 长度


def encode_frame(payload: bytes,
                 max_payload_len: int = DEFAULT_MAX_PAYLOAD,
                 crc_func: Callable[[bytes], int] = crc16_ccitt_false) -> bytes:
    """将用户自定义 payload 编码为完整二进制帧。

    协议层不解释 payload 内容。

    Args:
        payload:        用户自定义字节串（0..max_payload_len 字节）
        max_payload_len: 最大 payload 长度
        crc_func:       CRC 计算函数，默认 CRC-16/CCITT-FALSE

    Returns:
        完整的二进制帧，可直接发送。

    Raises:
        ValueError: payload 超长。
    """
    if len(payload) > max_payload_len:
        raise ValueError(
            f"Payload 过长: {len(payload)} > 最大允许 {max_payload_len}")

    # LEN: uint16 小端序
    len_bytes = struct.pack('<H', len(payload))

    # CRC 计算范围: LEN + PAYLOAD
    crc_data = len_bytes + payload
    crc_value = crc_func(crc_data)
    crc_bytes = struct.pack('<H', crc_value)

    # 拼接: SOF + LEN + PAYLOAD + CRC16 + EOF
    return SOF + len_bytes + payload + crc_bytes + EOF


def decode_frame(frame: bytes,
                 max_payload_len: int = DEFAULT_MAX_PAYLOAD,
                 crc_func: Callable[[bytes], int] = crc16_ccitt_false) -> bytes:
    """解码一个完整帧，校验通过后返回 payload。

    Args:
        frame:          完整帧字节串（含 SOF 和 EOF）
        max_payload_len: 最大 payload 长度
        crc_func:       CRC 计算函数

    Returns:
        payload 字节串。

    Raises:
        ValueError: 帧太短、SOF/EOF 错误、CRC 不匹配、长度异常。
    """
    if len(frame) < MIN_FRAME_SIZE:
        raise ValueError(f"帧太短: {len(frame)} < {MIN_FRAME_SIZE}")

    # 检查 SOF
    if frame[0] != SOF_BYTE1 or frame[1] != SOF_BYTE2:
        raise ValueError(
            f"SOF 错误: 0x{frame[0]:02X} 0x{frame[1]:02X}")

    # 解析 LEN
    payload_len = struct.unpack_from('<H', frame, 2)[0]

    if payload_len > max_payload_len:
        raise ValueError(
            f"PAYLOAD 长度异常: {payload_len} > 最大 {max_payload_len}")

    # 计算期望帧长
    expected_len = 2 + LEN_SIZE + payload_len + CRC_SIZE + EOF_SIZE
    if len(frame) < expected_len:
        raise ValueError(
            f"帧不完整: 有 {len(frame)} 字节, 需要 {expected_len} 字节")

    # 检查 EOF
    eof_idx = 2 + LEN_SIZE + payload_len + CRC_SIZE
    if frame[eof_idx] != EOF_BYTE1 or frame[eof_idx + 1] != EOF_BYTE2:
        raise ValueError(
            f"EOF 错误: 0x{frame[eof_idx]:02X} 0x{frame[eof_idx + 1]:02X}")

    # 提取 PAYLOAD
    payload = frame[2 + LEN_SIZE: 2 + LEN_SIZE + payload_len]

    # CRC 校验: 计算范围为 LEN + PAYLOAD
    crc_received = struct.unpack_from(
        '<H', frame, 2 + LEN_SIZE + payload_len)[0]
    crc_computed = crc_func(frame[2: 2 + LEN_SIZE + payload_len])

    if crc_received != crc_computed:
        raise ValueError(
            f"CRC 不匹配: 收到 0x{crc_received:04X}, "
            f"计算 0x{crc_computed:04X}")

    return payload


@dataclass
class ParserStats:
    """流解析器统计信息。"""
    rx_bytes: int = 0          # 已接收字节数
    rx_frames: int = 0         # 成功解析帧数
    crc_errors: int = 0        # CRC 错误次数
    eof_errors: int = 0        # EOF 错误次数
    sync_losses: int = 0       # 同步丢失次数（跳过噪声字节）
    len_errors: int = 0        # 长度异常次数
    dropped_frames: int = 0    # 超长 payload 丢弃帧数
    fps: float = 0.0           # 近 1 秒帧率
    _window_start: float = 0.0
    _window_frames: int = 0

    def tick_frame(self):
        """记录一帧成功解析。"""
        import time
        self.rx_frames += 1
        self._window_frames += 1

        now = time.monotonic()
        if self._window_start == 0.0:
            self._window_start = now
        elapsed = now - self._window_start
        if elapsed >= 1.0:
            self.fps = round(self._window_frames / elapsed, 1)
            self._window_start = now
            self._window_frames = 0


class StreamParser:
    """串口流解析器。

    处理：
      - 半包（等待更多数据）
      - 粘包（一次解析多帧）
      - 前面有噪声字节（跳过直到找到 SOF）
      - CRC 错误后恢复
      - 长度异常后恢复
      - EOF 错误后恢复

    用法：
        parser = StreamParser()
        while True:
            data = serial.read(128)
            payloads = parser.feed(data)
            for payload in payloads:
                handle_payload(payload)  # 用户自行解析 payload
    """

    def __init__(self,
                 max_payload_len: int = DEFAULT_MAX_PAYLOAD,
                 crc_func: Callable[[bytes], int] = crc16_ccitt_false):
        self.max_payload_len = max_payload_len
        self.crc_func = crc_func
        self._buf = bytearray()
        self.stats = ParserStats()

    def reset(self):
        """清空内部缓冲区和统计信息。"""
        self._buf.clear()
        self.stats = ParserStats()

    def feed(self, data: bytes) -> List[bytes]:
        """喂入原始字节，返回所有成功解码的 payload 列表。

        协议层只返回 payload，不解释其内容。
        用户拿到 payload 后自行解码。

        Args:
            data: 从串口读到的原始字节。

        Returns:
            payload 列表（可能为空）。
        """
        self._buf.extend(data)
        self.stats.rx_bytes += len(data)
        payloads = []

        while True:
            payload = self._try_parse_one()
            if payload is None:
                break
            payloads.append(payload)

        return payloads

    def _try_parse_one(self) -> Optional[bytes]:
        """尝试从缓冲区解析一个完整帧。

        成功时返回 payload 并从缓冲区移除已消费字节；
        失败时返回 None。
        """
        while True:
            # 查找 SOF
            sof_idx = self._find_sof()
            if sof_idx < 0:
                # 没有找到 SOF；保留最后一个字节（可能是 SOF 的第一个字节）
                if len(self._buf) > 1:
                    discarded = len(self._buf) - 1
                    self.stats.sync_losses += 1
                    del self._buf[:discarded]
                return None

            # 丢弃 SOF 之前的噪声字节
            if sof_idx > 0:
                self.stats.sync_losses += 1
                del self._buf[:sof_idx]

            # 至少需要 MIN_FRAME_SIZE 字节
            if len(self._buf) < MIN_FRAME_SIZE:
                return None

            # 解析 LEN 字段（偏移 2，2 字节小端序）
            payload_len = struct.unpack_from('<H', self._buf, 2)[0]

            # 长度异常检查
            if payload_len > self.max_payload_len:
                self.stats.len_errors += 1
                # 跳过这个 SOF，重新同步
                del self._buf[:2]
                continue

            # 计算完整帧长
            frame_len = 2 + LEN_SIZE + payload_len + CRC_SIZE + EOF_SIZE
            if len(self._buf) < frame_len:
                # 半包：等待更多数据
                return None

            # 提取完整帧
            frame = bytes(self._buf[:frame_len])

            # 检查 EOF（在 CRC 之前先检查 EOF，快速排除无效帧）
            eof_idx = 2 + LEN_SIZE + payload_len + CRC_SIZE
            if frame[eof_idx] != EOF_BYTE1 or frame[eof_idx + 1] != EOF_BYTE2:
                self.stats.eof_errors += 1
                del self._buf[:2]
                continue

            # 尝试解码（含 CRC 校验）
            try:
                payload = decode_frame(
                    frame,
                    max_payload_len=self.max_payload_len,
                    crc_func=self.crc_func)
            except ValueError:
                # CRC 错误或其他解码失败；跳过这个 SOF
                self.stats.crc_errors += 1
                del self._buf[:2]
                continue

            # 成功：移除已消费字节
            del self._buf[:frame_len]
            self.stats.tick_frame()
            return payload

    def _find_sof(self) -> int:
        """在缓冲区中查找 SOF 位置，未找到返回 -1。"""
        buf = self._buf
        for i in range(len(buf) - 1):
            if buf[i] == SOF_BYTE1 and buf[i + 1] == SOF_BYTE2:
                return i
        return -1
