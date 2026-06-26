"""Capture: produce a :class:`HandCapture` from video, a file, or synthesis."""

from .synthetic import synthesize_capture
from .io import load_capture, save_capture
from .video import VideoCaptureError, capture_from_video, mediapipe_available

__all__ = [
    "synthesize_capture",
    "load_capture",
    "save_capture",
    "capture_from_video",
    "mediapipe_available",
    "VideoCaptureError",
]
