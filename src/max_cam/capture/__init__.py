"""Video frame capture interfaces and PyAV/synthetic providers."""

from __future__ import annotations

from max_cam.capture.base import CapturedFrame, FrameProvider
from max_cam.capture.mock import (
    DEFAULT_SYNTHETIC_SCENES,
    MockFrameProvider,
    SyntheticSceneProfile,
    SyntheticStage,
)

__all__ = [
    "CapturedFrame",
    "DEFAULT_SYNTHETIC_SCENES",
    "FrameProvider",
    "MockFrameProvider",
    "SyntheticSceneProfile",
    "SyntheticStage",
]
