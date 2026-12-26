"""UVC hardware control abstractions and platform backends."""

from __future__ import annotations

from max_cam.uvc.base import (
    AUTO_MODE_CONTROLS,
    DIGITAL_NEUTRAL_CONTROLS,
    OPTIMIZABLE_SENSOR_CONTROLS,
    UVCController,
)
from max_cam.uvc.factory import create_uvc_controller, discover_uvc_devices, resolve_device
from max_cam.uvc.linux_v4l2 import V4L2UVCController, parse_v4l2_ctrls_output
from max_cam.uvc.mock import MockUVCController, default_c920_mock_specs
from max_cam.uvc.windows_dshow import DirectShowUVCController, list_dshow_devices

__all__ = [
    "AUTO_MODE_CONTROLS",
    "DIGITAL_NEUTRAL_CONTROLS",
    "DirectShowUVCController",
    "MockUVCController",
    "OPTIMIZABLE_SENSOR_CONTROLS",
    "UVCController",
    "V4L2UVCController",
    "create_uvc_controller",
    "default_c920_mock_specs",
    "discover_uvc_devices",
    "list_dshow_devices",
    "parse_v4l2_ctrls_output",
    "resolve_device",
]
