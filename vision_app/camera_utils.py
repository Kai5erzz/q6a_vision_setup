"""
Compatibility wrapper for legacy vision_app scripts.

The implementation lives in vision_framework.camera.camera_utils so both the
new apps and the older test panels use the same high-speed camera path.
"""

import os
import sys

PROJECT_ROOT = os.path.expanduser("~/q6a_vision_setup")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from vision_framework.camera.camera_utils import (  # noqa: F401
    auto_detect_camera,
    build_gstreamer_pipeline,
    choose_best_mode,
    fourcc_str,
    gst_has_element,
    list_v4l2_modes,
    open_camera,
    open_capture,
    resolve_v4l2_mode,
    _probe_device_name,
)
