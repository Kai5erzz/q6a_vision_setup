"""
CRC-16/CCITT-FALSE implementation.

Algorithm:
  poly   = 0x1021
  init   = 0xFFFF
  xorout = 0x0000
  reflect in = False
  reflect out = False

Test vector:
  crc16_ccitt_false(b"123456789") == 0x29B1
"""


def crc16_ccitt_false(data: bytes) -> int:
    """Compute CRC-16/CCITT-FALSE over *data*.

    Args:
        data: input bytes

    Returns:
        16-bit CRC value (int, 0x0000..0xFFFF)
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


# Precomputed lookup table for faster CRC (optional, used by crc16_fast)
_CRC16_TABLE = None


def _build_table():
    """Build CRC-16/CCITT-FALSE lookup table (256 entries)."""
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
    """Table-driven CRC-16/CCITT-FALSE (faster for large data)."""
    global _CRC16_TABLE
    if _CRC16_TABLE is None:
        _CRC16_TABLE = _build_table()

    crc = 0xFFFF
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16_TABLE[((crc >> 8) ^ byte) & 0xFF]
    return crc
