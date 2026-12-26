"""UVC hardware control abstractions and platform backends."""

from __future__ import annotations

from max_cam.uvc.base import (
    AUTO_MODE_CONTROLS,
    DIGITAL_NEUTRAL_CONTROLS,
    OPTIMIZABLE_SENSOR_CONTROLS,
    UVCController,
)
from max_cam.uvc.mock import MockUVCController, default_c920_mock_specs

__all__ = [
    "AUTO_MODE_CONTROLS",
    "DIGITAL_NEUTRAL_CONTROLS",
    "MockUVCController",
    "OPTIMIZABLE_SENSOR_CONTROLS",
    "UVCController",
    "default_c920_mock_specs",
]
