#!/usr/bin/env python3
"""Project entrypoint for YOLO model conversion command planning."""

import os
import sys

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.yolo.model_convert import main


if __name__ == "__main__":
    main()
