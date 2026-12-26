"""Didactic guided calibration GUI package."""

from __future__ import annotations

from max_cam.gui.overlays import (
    FramingStatus,
    OverlayMode,
    analyze_framing,
    render_didactic_overlay,
)
from max_cam.gui.session import (
    STEP_DESCRIPTIONS,
    CalibrationStep,
    GuiCalibrationSession,
    GuiSessionArtifacts,
    GuiSessionConfig,
    LiveFrameSample,
)

__all__ = [
    "CalibrationStep",
    "FramingStatus",
    "GuiCalibrationSession",
    "GuiSessionArtifacts",
    "GuiSessionConfig",
    "LiveFrameSample",
    "OverlayMode",
    "STEP_DESCRIPTIONS",
    "analyze_framing",
    "render_didactic_overlay",
]
