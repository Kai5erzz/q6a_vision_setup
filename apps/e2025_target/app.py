#!/usr/bin/env python3
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)

from vision_framework.detection import E2025TargetDetector
from vision_framework.runtime.detector_app import add_common_app_args, run_detector_app
from vision_framework.utils.draw import draw_e2025_overlay


def main():
    parser = argparse.ArgumentParser(description="Q6A E2025 target detection app")
    add_common_app_args(parser, default_width=640, default_height=480,
                        default_fps=400, default_port=8095)
    parser.add_argument("--fast-mode", action="store_true")
    parser.add_argument("--with-laser", dest="target_only", action="store_false",
                        help="also detect laser dot and report laser-target error")
    parser.set_defaults(target_only=True)
    args = parser.parse_args()

    detector = E2025TargetDetector(
        target_only=args.target_only,
        fast_mode=args.fast_mode,
    )
    run_detector_app(
        detector,
        args,
        app_title="Q6A E2025 Target",
        draw_fn=draw_e2025_overlay,
        serial_payload="target",
    )


if __name__ == "__main__":
    main()
