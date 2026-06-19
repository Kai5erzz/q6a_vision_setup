"""通用二进制串口协议模块。

本模块提供帧头(0xA5 0x5A) + 长度 + 内容 + CRC16 + 帧尾(0x0D 0x0A) 的通用帧壳。
协议层不解释 PAYLOAD 内容，payload 由用户自行定义。
"""

from vision_framework.comm.crc16 import crc16_ccitt_false, crc16_ccitt_false_fast
from vision_framework.comm.protocol import (
    SOF, EOF, encode_frame, decode_frame, StreamParser, ParserStats,
)
from vision_framework.comm.serial_link import SerialLink

__version__ = "2.0.0"
