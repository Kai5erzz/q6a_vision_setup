"""
Message type definitions and pack/unpack functions.

All multi-byte values are little-endian.
"""

import struct

# ---------------------------------------------------------------------------
# Message ID constants
# ---------------------------------------------------------------------------

MSG_HEARTBEAT       = 0x01
MSG_PING            = 0x02
MSG_PONG            = 0x03
MSG_VISION_TARGET   = 0x10
MSG_VISION_TARGET_EXT = 0x11
MSG_GIMBAL_CMD      = 0x20
MSG_GIMBAL_STATUS   = 0x21
MSG_PARAM_SET       = 0x30
MSG_PARAM_ACK       = 0x31
MSG_DEBUG_TEXT      = 0x40
MSG_DEBUG_FLOATS    = 0x41

MSG_NAMES = {
    0x01: "HEARTBEAT",
    0x02: "PING",
    0x03: "PONG",
    0x10: "VISION_TARGET",
    0x11: "VISION_TARGET_EXT",
    0x20: "GIMBAL_CMD",
    0x21: "GIMBAL_STATUS",
    0x30: "PARAM_SET",
    0x31: "PARAM_ACK",
    0x40: "DEBUG_TEXT",
    0x41: "DEBUG_FLOATS",
}


def msg_name(msg_id: int) -> str:
    """Return human-readable name for message ID."""
    return MSG_NAMES.get(msg_id, f"UNKNOWN(0x{msg_id:02X})")


# ---------------------------------------------------------------------------
# Vision status constants
# ---------------------------------------------------------------------------

VISION_LOST      = 0
VISION_OK        = 1
VISION_NO_TARGET = 2
VISION_NO_LASER  = 3

VISION_STATUS_NAMES = {
    0: "LOST",
    1: "OK",
    2: "NO_TARGET",
    3: "NO_LASER",
}


# ---------------------------------------------------------------------------
# HEARTBEAT: uptime_ms (uint32) + status (uint8)
# ---------------------------------------------------------------------------

def pack_heartbeat(uptime_ms: int, status: int = 0) -> bytes:
    """Pack HEARTBEAT payload."""
    return struct.pack('<IB', uptime_ms & 0xFFFFFFFF, status & 0xFF)


def unpack_heartbeat(payload: bytes) -> dict:
    """Unpack HEARTBEAT payload."""
    if len(payload) < 5:
        raise ValueError(f"HEARTBEAT payload too short: {len(payload)} < 5")
    uptime_ms, status = struct.unpack('<IB', payload[:5])
    return {'uptime_ms': uptime_ms, 'status': status}


# ---------------------------------------------------------------------------
# PING: timestamp_ms (uint32)
# ---------------------------------------------------------------------------

def pack_ping(timestamp_ms: int) -> bytes:
    """Pack PING payload."""
    return struct.pack('<I', timestamp_ms & 0xFFFFFFFF)


def unpack_ping(payload: bytes) -> dict:
    """Unpack PING payload."""
    if len(payload) < 4:
        raise ValueError(f"PING payload too short: {len(payload)} < 4")
    timestamp_ms, = struct.unpack('<I', payload[:4])
    return {'timestamp_ms': timestamp_ms}


# ---------------------------------------------------------------------------
# PONG: timestamp_ms (uint32)
# ---------------------------------------------------------------------------

def pack_pong(timestamp_ms: int) -> bytes:
    """Pack PONG payload."""
    return struct.pack('<I', timestamp_ms & 0xFFFFFFFF)


def unpack_pong(payload: bytes) -> dict:
    """Unpack PONG payload."""
    if len(payload) < 4:
        raise ValueError(f"PONG payload too short: {len(payload)} < 4")
    timestamp_ms, = struct.unpack('<I', payload[:4])
    return {'timestamp_ms': timestamp_ms}


# ---------------------------------------------------------------------------
# VISION_TARGET: status(u8) + target_id(u8) + cx(f32) + cy(f32) +
#                err_x(f32) + err_y(f32) + confidence(f32)
# Payload size: 22 bytes
# ---------------------------------------------------------------------------

_VT_FMT = '<BB5f'  # 2 + 5*4 = 22 bytes
_VT_SIZE = struct.calcsize(_VT_FMT)


def pack_vision_target(status: int, target_id: int,
                       cx: float, cy: float,
                       err_x: float, err_y: float,
                       confidence: float) -> bytes:
    """Pack VISION_TARGET payload."""
    return struct.pack(_VT_FMT,
                       status & 0xFF,
                       target_id & 0xFF,
                       float(cx), float(cy),
                       float(err_x), float(err_y),
                       float(confidence))


def unpack_vision_target(payload: bytes) -> dict:
    """Unpack VISION_TARGET payload."""
    if len(payload) < _VT_SIZE:
        raise ValueError(
            f"VISION_TARGET payload too short: {len(payload)} < {_VT_SIZE}")
    status, target_id, cx, cy, err_x, err_y, conf = struct.unpack(
        _VT_FMT, payload[:_VT_SIZE])
    return {
        'status': status,
        'status_name': VISION_STATUS_NAMES.get(status, f"UNKNOWN({status})"),
        'target_id': target_id,
        'cx': cx, 'cy': cy,
        'err_x': err_x, 'err_y': err_y,
        'confidence': conf,
    }


# ---------------------------------------------------------------------------
# VISION_TARGET_EXT:
#   status(u8) + target_id(u8) + class_id(i16) +
#   cx(f32) + cy(f32) + err_x(f32) + err_y(f32) +
#   yaw_error_deg(f32) + pitch_error_deg(f32) + confidence(f32) +
#   bbox_x1(f32) + bbox_y1(f32) + bbox_x2(f32) + bbox_y2(f32)
# Payload size: 46 bytes
# ---------------------------------------------------------------------------

_VTE_FMT = '<BBh11f'  # 2+2+11*4 = 48 bytes... let me recalculate
# Actually: BB = 2, h = 2, 11f = 44 => total 48
_VTE_SIZE = struct.calcsize(_VTE_FMT)


def pack_vision_target_ext(status: int, target_id: int, class_id: int,
                           cx: float, cy: float,
                           err_x: float, err_y: float,
                           yaw_error_deg: float, pitch_error_deg: float,
                           confidence: float,
                           bbox_x1: float, bbox_y1: float,
                           bbox_x2: float, bbox_y2: float) -> bytes:
    """Pack VISION_TARGET_EXT payload."""
    return struct.pack(_VTE_FMT,
                       status & 0xFF,
                       target_id & 0xFF,
                       class_id,
                       float(cx), float(cy),
                       float(err_x), float(err_y),
                       float(yaw_error_deg), float(pitch_error_deg),
                       float(confidence),
                       float(bbox_x1), float(bbox_y1),
                       float(bbox_x2), float(bbox_y2))


def unpack_vision_target_ext(payload: bytes) -> dict:
    """Unpack VISION_TARGET_EXT payload."""
    if len(payload) < _VTE_SIZE:
        raise ValueError(
            f"VISION_TARGET_EXT payload too short: {len(payload)} < {_VTE_SIZE}")
    (status, target_id, class_id,
     cx, cy, err_x, err_y,
     yaw_err, pitch_err, conf,
     bx1, by1, bx2, by2) = struct.unpack(_VTE_FMT, payload[:_VTE_SIZE])
    return {
        'status': status,
        'status_name': VISION_STATUS_NAMES.get(status, f"UNKNOWN({status})"),
        'target_id': target_id,
        'class_id': class_id,
        'cx': cx, 'cy': cy,
        'err_x': err_x, 'err_y': err_y,
        'yaw_error_deg': yaw_err,
        'pitch_error_deg': pitch_err,
        'confidence': conf,
        'bbox_x1': bx1, 'bbox_y1': by1,
        'bbox_x2': bx2, 'bbox_y2': by2,
    }


# ---------------------------------------------------------------------------
# DEBUG_TEXT: UTF-8 text (length from frame LEN field)
# ---------------------------------------------------------------------------

def pack_debug_text(text: str) -> bytes:
    """Pack DEBUG_TEXT payload."""
    return text.encode('utf-8')


def unpack_debug_text(payload: bytes) -> dict:
    """Unpack DEBUG_TEXT payload."""
    return {'text': payload.decode('utf-8', errors='replace')}


# ---------------------------------------------------------------------------
# DEBUG_FLOATS: timestamp_ms(u32) + count(u8) + float32[count]
# ---------------------------------------------------------------------------

def pack_debug_floats(timestamp_ms: int, values: list) -> bytes:
    """Pack DEBUG_FLOATS payload."""
    count = len(values)
    if count > 60:
        raise ValueError(f"Too many floats: {count} > 60")
    header = struct.pack('<IB', timestamp_ms & 0xFFFFFFFF, count)
    if count > 0:
        body = struct.pack(f'<{count}f', *[float(v) for v in values])
    else:
        body = b""
    return header + body


def unpack_debug_floats(payload: bytes) -> dict:
    """Unpack DEBUG_FLOATS payload."""
    if len(payload) < 5:
        raise ValueError(f"DEBUG_FLOATS payload too short: {len(payload)} < 5")
    timestamp_ms, count = struct.unpack('<IB', payload[:5])
    expected = 5 + count * 4
    if len(payload) < expected:
        raise ValueError(
            f"DEBUG_FLOATS payload too short for {count} floats: {len(payload)} < {expected}")
    values = []
    if count > 0:
        values = list(struct.unpack(f'<{count}f', payload[5:expected]))
    return {'timestamp_ms': timestamp_ms, 'count': count, 'values': values}


# ---------------------------------------------------------------------------
# Dispatch: unpack any message by msg_id
# ---------------------------------------------------------------------------

_UNPACKERS = {
    MSG_HEARTBEAT: unpack_heartbeat,
    MSG_PING: unpack_ping,
    MSG_PONG: unpack_pong,
    MSG_VISION_TARGET: unpack_vision_target,
    MSG_VISION_TARGET_EXT: unpack_vision_target_ext,
    MSG_DEBUG_TEXT: unpack_debug_text,
    MSG_DEBUG_FLOATS: unpack_debug_floats,
}


def unpack_any(msg_id: int, payload: bytes) -> dict:
    """Unpack payload by message ID.

    Returns dict with decoded fields, or raw hex if unknown.
    """
    fn = _UNPACKERS.get(msg_id)
    if fn:
        return fn(payload)
    return {'raw_hex': payload.hex(), 'raw_len': len(payload)}
