#!/usr/bin/env python3
"""
Track Packet Receiver — reads and decodes comm protocol packets.

Uses the comm library's StreamParser (SOF=0xAA 0x55) to receive and decode
VISION_TARGET and other message types. Prints per-second statistics.

Usage:
    python3 scripts/track_packet_receiver.py --port /dev/ttyHS1 --baud 115200
    python3 scripts/track_packet_receiver.py --port /dev/ttyUSB0 --hex
"""

import argparse
import os
import signal
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from comm.protocol import StreamParser
from comm.messages import (
    msg_name, unpack_any,
    MSG_VISION_TARGET, MSG_VISION_TARGET_EXT,
    VISION_STATUS_NAMES,
)


_running = True


def signal_handler(sig, frame):
    global _running
    _running = False


signal.signal(signal.SIGINT, signal_handler)


def main():
    parser = argparse.ArgumentParser(
        description="Track Packet Receiver (comm protocol)")
    parser.add_argument("--port", default="/dev/ttyHS1",
                        help="Serial port (default: /dev/ttyHS1)")
    parser.add_argument("--baud", type=int, default=115200,
                        help="Baud rate (default: 115200)")
    parser.add_argument("--hex", action="store_true",
                        help="Print raw payload hex")
    parser.add_argument("--csv", action="store_true",
                        help="Save log to CSV")
    args = parser.parse_args()

    import serial as pyserial

    print(f"[RECV] Opening {args.port} @ {args.baud}...")
    try:
        ser = pyserial.Serial(port=args.port, baudrate=args.baud, timeout=0.1)
    except Exception as e:
        print(f"[ERROR] Cannot open {args.port}: {e}")
        sys.exit(1)

    print(f"[RECV] Listening... (Ctrl+C to stop)")
    print(f"[RECV] Protocol: comm (SOF=0xAA 0x55)")
    print()

    # CSV setup
    csv_file = None
    csv_writer = None
    if args.csv:
        import csv
        log_dir = os.path.expanduser("~/q6a_vision_setup/logs")
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(log_dir, f"track_recv_{ts}.csv")
        csv_file = open(csv_path, 'w', newline='')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['time', 'seq', 'msg_id', 'msg_name', 'status',
                             'cx', 'cy', 'err_x', 'err_y', 'confidence'])
        print(f"[RECV] CSV: {csv_path}")

    parser_obj = StreamParser()
    stats_timer = time.monotonic()
    total_packets = 0
    window_count = 0
    window_start = time.monotonic()
    rx_hz = 0.0

    # Latest target for stats
    latest = {'status': 0, 'cx': 0, 'cy': 0, 'err_x': 0, 'err_y': 0,
              'confidence': 0, 'msg_name': '-'}

    while _running:
        try:
            data = ser.read(ser.in_waiting or 1)
        except pyserial.SerialException:
            time.sleep(0.01)
            continue

        if not data:
            continue

        packets = parser_obj.feed(data)

        for pkt in packets:
            total_packets += 1
            window_count += 1
            name = msg_name(pkt.msg_id)

            try:
                decoded = unpack_any(pkt.msg_id, pkt.payload)
            except Exception as e:
                decoded = {'error': str(e)}

            # Update latest for VISION_TARGET
            if pkt.msg_id in (MSG_VISION_TARGET, MSG_VISION_TARGET_EXT):
                latest['status'] = decoded.get('status', 0)
                latest['cx'] = decoded.get('cx', 0)
                latest['cy'] = decoded.get('cy', 0)
                latest['err_x'] = decoded.get('err_x', 0)
                latest['err_y'] = decoded.get('err_y', 0)
                latest['confidence'] = decoded.get('confidence', 0)
                latest['msg_name'] = decoded.get('status_name', name)

            if args.hex:
                now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                print(f"  [{now}] seq={pkt.seq} msg=0x{pkt.msg_id:02X}({name}) "
                      f"payload={pkt.payload.hex()} decoded={decoded}")

            if csv_writer:
                csv_writer.writerow([
                    datetime.now().isoformat(), pkt.seq,
                    f"0x{pkt.msg_id:02X}", name,
                    latest['status'],
                    f"{latest['cx']:.1f}", f"{latest['cy']:.1f}",
                    f"{latest['err_x']:.1f}", f"{latest['err_y']:.1f}",
                    f"{latest['confidence']:.3f}",
                ])

        # FPS calc
        now = time.monotonic()
        elapsed = now - window_start
        if elapsed >= 1.0:
            rx_hz = round(window_count / elapsed, 1)
            window_start = now
            window_count = 0

        # Print stats every second
        if now - stats_timer >= 1.0:
            s = parser_obj.stats
            status_str = latest['msg_name']
            print(f"[STATS] rx={rx_hz:.0f}Hz pkts={total_packets} "
                  f"crc_err={s.crc_errors} sync_loss={s.sync_losses} "
                  f"target={status_str} "
                  f"cx={latest['cx']:.1f} cy={latest['cy']:.1f} "
                  f"err=({latest['err_x']:.1f},{latest['err_y']:.1f}) "
                  f"conf={latest['confidence']:.3f}")
            stats_timer = now

    ser.close()
    if csv_file:
        csv_file.close()
        print(f"[RECV] CSV saved.")

    s = parser_obj.stats
    print(f"\n[RECV] Done. Total: {total_packets} packets, "
          f"{s.crc_errors} CRC errors, {s.sync_losses} sync losses.")


if __name__ == "__main__":
    main()
