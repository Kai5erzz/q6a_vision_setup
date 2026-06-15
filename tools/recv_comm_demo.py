#!/usr/bin/env python3
"""
Serial communication demo — receiver.

Receives and decodes packets from serial port.

Usage:
    python3 recv_comm_demo.py --port /dev/ttyS6 --baud 115200
    python3 recv_comm_demo.py --port /dev/ttyUSB0 --hex
    python3 recv_comm_demo.py --port /dev/ttyUSB0 --csv
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))
from comm.serial_link import SerialLink
from comm.messages import msg_name, unpack_any


def main():
    parser = argparse.ArgumentParser(description="Serial comm demo receiver")
    parser.add_argument("--port", required=True, help="Serial port (e.g. /dev/ttyS6)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate")
    parser.add_argument("--hex", action="store_true",
                        help="Print raw payload hex")
    parser.add_argument("--csv", action="store_true",
                        help="Save log to CSV file")
    parser.add_argument("--stats", action="store_true",
                        help="Print stats every second")
    args = parser.parse_args()

    # CSV setup
    csv_writer = None
    csv_file = None
    if args.csv:
        log_dir = os.path.expanduser("~/q6a_vision_setup/logs")
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(log_dir, f"comm_recv_log_{ts}.csv")
        csv_file = open(csv_path, 'w', newline='')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['timestamp', 'seq', 'msg_id', 'msg_name',
                             'payload_len', 'payload_hex', 'decoded'])
        print(f"[RECV] CSV log: {csv_path}")

    print(f"[RECV] Opening {args.port} @ {args.baud}...")
    print(f"[RECV] Press Ctrl+C to stop")
    print()

    stats_timer = time.monotonic()
    local_count = 0

    try:
        with SerialLink(args.port, args.baud) as link:
            print(f"[RECV] Listening...")
            print()

            while True:
                packets = link.read_packets()

                for pkt in packets:
                    local_count += 1
                    now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    name = msg_name(pkt.msg_id)

                    # Decode payload
                    try:
                        decoded = unpack_any(pkt.msg_id, pkt.payload)
                    except Exception as e:
                        decoded = {'error': str(e)}

                    # Print
                    line = (f"[{now}] #{local_count} seq={pkt.seq} "
                            f"msg=0x{pkt.msg_id:02X}({name}) "
                            f"len={len(pkt.payload)}")

                    if args.hex:
                        line += f" hex={pkt.payload.hex()}"

                    # Add key decoded values
                    if 'cx' in decoded and 'cy' in decoded:
                        line += f" cx={decoded['cx']:.1f} cy={decoded['cy']:.1f}"
                    if 'err_x' in decoded:
                        line += f" err=({decoded['err_x']:.1f},{decoded['err_y']:.1f})"
                    if 'confidence' in decoded:
                        line += f" conf={decoded['confidence']:.3f}"
                    if 'text' in decoded:
                        line += f" \"{decoded['text']}\""
                    if 'values' in decoded:
                        vals = decoded['values']
                        line += f" [{', '.join(f'{v:.3f}' for v in vals[:6])}]"

                    print(line)

                    # CSV
                    if csv_writer:
                        csv_writer.writerow([
                            now, pkt.seq, f"0x{pkt.msg_id:02X}", name,
                            len(pkt.payload),
                            pkt.payload.hex() if args.hex else "",
                            str(decoded),
                        ])

                # Stats
                if args.stats:
                    now_t = time.monotonic()
                    if now_t - stats_timer >= 2.0:
                        s = link.stats
                        print(f"  [STATS] rx_frames={s.rx_frames} "
                              f"crc_errors={s.crc_errors} "
                              f"sync_losses={s.sync_losses} "
                              f"fps={s.fps} "
                              f"last_seq={s.last_seq}")
                        stats_timer = now_t

    except KeyboardInterrupt:
        print(f"\n[RECV] Stopped. Total received: {local_count}")
        s = link.stats if hasattr(link, 'stats') else None
        if s:
            print(f"  rx_bytes={s.rx_bytes} rx_frames={s.rx_frames} "
                  f"crc_errors={s.crc_errors} sync_losses={s.sync_losses}")
    except ConnectionError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    finally:
        if csv_file:
            csv_file.close()
            print(f"[RECV] CSV saved.")


if __name__ == "__main__":
    main()
