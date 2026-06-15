#!/usr/bin/env python3
"""
Serial communication demo — sender.

Sends test packets over serial port in various modes.

Usage:
    python3 send_comm_demo.py --port /dev/ttyUSB0 --mode heartbeat --rate 10
    python3 send_comm_demo.py --port /dev/ttyS6 --mode vision_sine --rate 20
    python3 send_comm_demo.py --port /dev/ttyUSB0 --mode ping
    python3 send_comm_demo.py --port /dev/ttyUSB0 --mode debug_text --rate 5
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))
from comm.serial_link import SerialLink
from comm.messages import (
    msg_name, MSG_HEARTBEAT, MSG_PING, MSG_VISION_TARGET, MSG_DEBUG_TEXT,
    MSG_DEBUG_FLOATS, VISION_OK,
    pack_debug_floats,
)


def run_heartbeat(link, rate):
    """Send HEARTBEAT at given rate."""
    print(f"[SEND] HEARTBEAT @ {rate} Hz")
    interval = 1.0 / rate if rate > 0 else 1.0
    count = 0
    while True:
        t0 = time.monotonic()
        seq = link.send_heartbeat(status=0)
        count += 1
        print(f"  [{count}] seq={seq} msg=HEARTBEAT payload=5B")
        elapsed = time.monotonic() - t0
        time.sleep(max(0, interval - elapsed))


def run_ping(link, rate):
    """Send PING and listen for PONG."""
    print(f"[SEND] PING @ {rate} Hz (listening for PONG)")
    interval = 1.0 / rate if rate > 0 else 1.0
    count = 0
    while True:
        t0 = time.monotonic()
        seq = link.send_ping()
        count += 1
        print(f"  [{count}] seq={seq} msg=PING payload=4B")

        # Listen for PONG briefly
        t_listen = time.monotonic()
        while time.monotonic() - t_listen < 0.5:
            for pkt in link.read_packets():
                name = msg_name(pkt.msg_id)
                print(f"  [RX] seq={pkt.seq} msg={name} payload={len(pkt.payload)}B")
                if pkt.payload:
                    print(f"       hex={pkt.payload.hex()}")

        elapsed = time.monotonic() - t0
        time.sleep(max(0, interval - elapsed))


def run_vision_sine(link, rate):
    """Simulate vision target moving in a sine wave."""
    print(f"[SEND] VISION_TARGET (sine wave) @ {rate} Hz")
    interval = 1.0 / rate if rate > 0 else 0.05
    count = 0
    t_start = time.monotonic()

    while True:
        t0 = time.monotonic()
        elapsed = t0 - t_start

        # Sine wave motion
        cx = 640.0 + 200.0 * math.sin(elapsed * 2.0)
        cy = 360.0 + 100.0 * math.sin(elapsed * 1.3)
        err_x = cx - 640.0
        err_y = cy - 360.0
        confidence = 0.8 + 0.2 * math.sin(elapsed * 0.5)

        seq = link.send_vision_target(
            status=VISION_OK,
            target_id=0,
            cx=cx, cy=cy,
            err_x=err_x, err_y=err_y,
            confidence=confidence,
        )
        count += 1
        print(f"  [{count}] seq={seq} msg=VISION_TARGET "
              f"cx={cx:.1f} cy={cy:.1f} err=({err_x:.1f},{err_y:.1f}) "
              f"conf={confidence:.3f}")

        elapsed_work = time.monotonic() - t0
        time.sleep(max(0, interval - elapsed_work))


def run_debug_text(link, rate):
    """Send DEBUG_TEXT messages."""
    print(f"[SEND] DEBUG_TEXT @ {rate} Hz")
    interval = 1.0 / rate if rate > 0 else 1.0
    count = 0

    while True:
        t0 = time.monotonic()
        uptime_ms = int(time.monotonic() * 1000)
        text = f"hello #{count} uptime={uptime_ms}ms"
        seq = link.send_debug_text(text)
        count += 1
        print(f"  [{count}] seq={seq} msg=DEBUG_TEXT \"{text}\"")

        elapsed = time.monotonic() - t0
        time.sleep(max(0, interval - elapsed))


def run_debug_floats(link, rate):
    """Send DEBUG_FLOATS messages."""
    print(f"[SEND] DEBUG_FLOATS @ {rate} Hz")
    interval = 1.0 / rate if rate > 0 else 1.0
    count = 0

    while True:
        t0 = time.monotonic()
        ts = int(time.monotonic() * 1000) & 0xFFFFFFFF
        values = [math.sin(ts / 1000.0 + i) for i in range(4)]
        payload = pack_debug_floats(ts, values)
        seq = link.send_packet(MSG_DEBUG_FLOATS, payload)
        count += 1
        print(f"  [{count}] seq={seq} msg=DEBUG_FLOATS "
              f"values=[{', '.join(f'{v:.3f}' for v in values)}]")

        elapsed = time.monotonic() - t0
        time.sleep(max(0, interval - elapsed))


def main():
    parser = argparse.ArgumentParser(description="Serial comm demo sender")
    parser.add_argument("--port", required=True, help="Serial port (e.g. /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate")
    parser.add_argument("--rate", type=float, default=10, help="Send rate (Hz)")
    parser.add_argument("--mode", default="heartbeat",
                        choices=["heartbeat", "ping", "vision_sine",
                                 "debug_text", "debug_floats"],
                        help="Send mode")
    args = parser.parse_args()

    print(f"[SEND] Opening {args.port} @ {args.baud}...")
    print(f"[SEND] Mode: {args.mode}, Rate: {args.rate} Hz")
    print()

    try:
        with SerialLink(args.port, args.baud) as link:
            print(f"[SEND] Connected. Sending...")
            print()

            if args.mode == "heartbeat":
                run_heartbeat(link, args.rate)
            elif args.mode == "ping":
                run_ping(link, args.rate)
            elif args.mode == "vision_sine":
                run_vision_sine(link, args.rate)
            elif args.mode == "debug_text":
                run_debug_text(link, args.rate)
            elif args.mode == "debug_floats":
                run_debug_floats(link, args.rate)

    except KeyboardInterrupt:
        print("\n[SEND] Stopped.")
    except ConnectionError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
