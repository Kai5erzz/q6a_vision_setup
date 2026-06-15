#!/usr/bin/env python3
"""
Scan and list all available serial ports.

Usage:
    python3 list_serial_ports.py
    python3 list_serial_ports.py --save
"""

import glob
import os
import sys

try:
    from serial.tools.list_ports import comports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


def scan_serial_devices():
    """Scan for serial devices using pyserial and glob."""
    devices = []

    # Method 1: pyserial comports
    if HAS_SERIAL:
        for port in comports():
            devices.append({
                'device': port.device,
                'description': port.description,
                'hwid': port.hwid,
                'source': 'pyserial',
            })

    # Method 2: glob common Linux serial patterns
    patterns = [
        '/dev/ttyUSB*',
        '/dev/ttyACM*',
        '/dev/ttyTHS*',
        '/dev/ttyS*',
        '/dev/ttyHS*',
    ]

    known_devices = {d['device'] for d in devices}

    for pattern in patterns:
        for dev in sorted(glob.glob(pattern)):
            if dev in known_devices:
                continue

            # Try to read device name from sysfs
            basename = os.path.basename(dev)
            name = ""
            sysfs = f"/sys/class/video4linux/{basename}/name"
            # For serial, try tty sysfs
            tty_sysfs = f"/sys/class/tty/{basename}/device/driver"
            if os.path.islink(tty_sysfs):
                try:
                    name = os.path.basename(os.readlink(tty_sysfs))
                except Exception:
                    pass

            devices.append({
                'device': dev,
                'description': name or 'unknown',
                'hwid': '',
                'source': 'glob',
            })

    return devices


def main():
    import argparse
    parser = argparse.ArgumentParser(description="List serial ports")
    parser.add_argument("--save", action="store_true",
                        help="Save output to logs/serial_ports.txt")
    args = parser.parse_args()

    print("[SERIAL] Scanning serial ports...")
    print()

    devices = scan_serial_devices()

    if not devices:
        print("No serial devices found.")
        print("  Hint: plug in a USB-serial adapter or check /dev/ttyS* devices.")
        return

    # Header
    print(f"{'Device':<20} {'Description':<40} {'HWID':<30} {'Source'}")
    print("-" * 100)

    lines = []
    for d in devices:
        line = f"{d['device']:<20} {d['description']:<40} {d['hwid']:<30} {d['source']}"
        print(line)
        lines.append(line)

    print(f"\nTotal: {len(devices)} device(s)")

    if args.save:
        out_dir = os.path.expanduser("~/q6a_vision_setup/logs")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "serial_ports.txt")
        with open(out_path, 'w') as f:
            f.write(f"# Serial ports scan - {__import__('datetime').datetime.now()}\n")
            f.write(f"{'Device':<20} {'Description':<40} {'HWID':<30} {'Source'}\n")
            f.write("-" * 100 + "\n")
            for line in lines:
                f.write(line + "\n")
            f.write(f"\nTotal: {len(devices)} device(s)\n")
        print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
