"""
comm — Universal serial communication library for Q6A / Jetson / STM32.

Binary frame protocol with CRC-16, auto-sync, half/packed frame handling.

Usage:
    from comm.protocol import encode_packet, decode_packet, StreamParser
    from comm.messages import pack_vision_target, unpack_vision_target, MSG_VISION_TARGET
    from comm.serial_link import SerialLink
"""

from comm.protocol import encode_packet, decode_packet, StreamParser, Packet
from comm.messages import (
    MSG_HEARTBEAT, MSG_PING, MSG_PONG,
    MSG_VISION_TARGET, MSG_VISION_TARGET_EXT,
    MSG_GIMBAL_CMD, MSG_GIMBAL_STATUS,
    MSG_PARAM_SET, MSG_PARAM_ACK,
    MSG_DEBUG_TEXT, MSG_DEBUG_FLOATS,
    pack_heartbeat, unpack_heartbeat,
    pack_ping, unpack_ping,
    pack_pong, unpack_pong,
    pack_vision_target, unpack_vision_target,
    pack_vision_target_ext, unpack_vision_target_ext,
    pack_debug_text, unpack_debug_text,
    pack_debug_floats, unpack_debug_floats,
)
from comm.serial_link import SerialLink

__version__ = "1.0.0"
