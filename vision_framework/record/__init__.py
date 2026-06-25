"""Record & Replay subsystem for offline debugging and regression testing.

Provides:
- FrameRecorder: non-blocking frame capture with ring buffer + async writer
- ReplaySource: cv2.VideoCapture-compatible replay from recorded sessions
- clip_utils: trim/extract sub-clips from long recordings
"""

from .recorder import FrameRecorder, RecordingSession
from .replay_source import ReplaySource

__all__ = [
    "FrameRecorder",
    "RecordingSession",
    "ReplaySource",
]
