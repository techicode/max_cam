"""Video frame capture interfaces and PyAV/synthetic providers."""

from __future__ import annotations

from max_cam.capture.base import CapturedFrame, FrameProvider
from max_cam.capture.mock import (
    DEFAULT_SYNTHETIC_SCENES,
    MockFrameProvider,
    SyntheticSceneProfile,
    SyntheticStage,
)
from max_cam.capture.preview_live import run_live_preview
from max_cam.capture.pyav import (
    PyAVFrameProvider,
    list_av_video_devices,
    parse_ffmpeg_dshow_devices,
    parse_v4l2_devices,
)

__all__ = [
    "CapturedFrame",
    "DEFAULT_SYNTHETIC_SCENES",
    "FrameProvider",
    "MockFrameProvider",
    "PyAVFrameProvider",
    "SyntheticSceneProfile",
    "SyntheticStage",
    "list_av_video_devices",
    "parse_ffmpeg_dshow_devices",
    "parse_v4l2_devices",
    "run_live_preview",
]
