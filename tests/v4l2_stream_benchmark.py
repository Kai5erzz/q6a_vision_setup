#!/usr/bin/env python3
import argparse
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Measure low-level V4L2 stream FPS with v4l2-ctl")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--method", choices=["mmap", "userptr", "read"],
                        default="mmap")
    args = parser.parse_args()

    stream_arg = {
        "mmap": "--stream-mmap",
        "userptr": "--stream-user",
        "read": "--stream-read",
    }[args.method]
    cmd = [
        "v4l2-ctl",
        "-d", args.device,
        f"--set-fmt-video=width={args.width},height={args.height},pixelformat={args.fourcc}",
        f"--set-parm={args.fps:g}",
        stream_arg,
        f"--stream-count={args.count}",
        "--stream-to=/dev/null",
    ]
    print("[V4L2] " + " ".join(cmd))
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    print(proc.stdout, end="")
    rates = [float(x) for x in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s+fps",
                                           proc.stdout)]
    if rates:
        print(f"[RESULT] last_fps={rates[-1]:.2f} max_fps={max(rates):.2f}")
    return proc.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError:
        print("[ERROR] v4l2-ctl not found. Install: sudo apt install v4l-utils",
              file=sys.stderr)
        raise SystemExit(1)
