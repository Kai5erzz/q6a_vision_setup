"""
CRC-16/CCITT-FALSE 实现。

算法参数：
  poly   = 0x1021
  init   = 0xFFFF
  xorout = 0x0000
  reflect in = False
  reflect out = False

测试向量：
  crc16_ccitt_false(b"123456789") == 0x29B1
"""


def crc16_ccitt_false(data: bytes) -> int:
    """计算 CRC-16/CCITT-FALSE。

    Args:
        data: 输入字节串

    Returns:
        16 位 CRC 值 (0x0000..0xFFFF)
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = (crc << 1) ^ 0x1021
            else:
                crc = crc << 1
            crc &= 0xFFFF
    return crc


# 预计算查找表，加速 CRC 计算
_CRC16_TABLE = None


def _build_table():
    """构建 CRC-16/CCITT-FALSE 查找表（256 项）。"""
    table = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = (crc << 1) ^ 0x1021
            else:
                crc = crc << 1
            crc &= 0xFFFF
        table.append(crc)
    return table


def crc16_ccitt_false_fast(data: bytes) -> int:
    """查表法 CRC-16/CCITT-FALSE（大数据量时更快）。"""
    global _CRC16_TABLE
    if _CRC16_TABLE is None:
        _CRC16_TABLE = _build_table()

    crc = 0xFFFF
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16_TABLE[((crc >> 8) ^ byte) & 0xFF]
    return crc
