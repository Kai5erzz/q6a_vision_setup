#!/usr/bin/env python3
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)

from vision_framework.detection import YellowBlockDetector
from vision_framework.runtime.detector_app import add_common_app_args, run_detector_app
from vision_framework.utils.draw import draw_yellow_overlay


def main():
    parser = argparse.ArgumentParser(description="Q6A yellow block tracking app")
    add_common_app_args(parser, default_width=640, default_height=480,
                        default_fps=400, default_port=8094)
    parser.add_argument("--h-min", type=int, default=22)
    parser.add_argument("--h-max", type=int, default=40)
    parser.add_argument("--s-min", type=int, default=80)
    parser.add_argument("--v-min", type=int, default=100)
    parser.add_argument("--min-area", type=float, default=100)
    parser.add_argument("--max-area", type=float, default=999999)
    parser.add_argument("--morph-kernel", type=int, default=5)
    parser.add_argument("--target-select", choices=["largest", "center"],
                        default="largest")
    args = parser.parse_args()

    detector = YellowBlockDetector(
        h_min=args.h_min,
        h_max=args.h_max,
        s_min=args.s_min,
        v_min=args.v_min,
        min_area=args.min_area,
        max_area=args.max_area,
        morph_kernel=args.morph_kernel,
        target_select=args.target_select,
    )
    run_detector_app(
        detector,
        args,
        app_title="Q6A Yellow Block",
        draw_fn=draw_yellow_overlay,
        serial_payload="error",
    )


if __name__ == "__main__":
    main()
