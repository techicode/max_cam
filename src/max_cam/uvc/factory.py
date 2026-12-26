"""Cross-platform UVC controller discovery and instantiation factory."""

from __future__ import annotations

import sys

from max_cam.capture.pyav import list_av_video_devices
from max_cam.exceptions import DeviceNotFoundError
from max_cam.models import UVCDeviceInfo
from max_cam.uvc.base import UVCController
from max_cam.uvc.linux_v4l2 import V4L2UVCController
from max_cam.uvc.windows_dshow import DirectShowUVCController, list_dshow_devices


def discover_uvc_devices(*, platform_name: str | None = None) -> list[UVCDeviceInfo]:
    """Discover available video/UVC devices on the active OS."""
    plat = platform_name or sys.platform
    if plat == "win32":
        devs = list_dshow_devices()
        if devs:
            return devs
    return list_av_video_devices(platform_name=plat)


def resolve_device(
    device: str | UVCDeviceInfo | None,
    *,
    platform_name: str | None = None,
) -> UVCDeviceInfo:
    """Resolve a user-supplied device name/ID (or first non-virtual camera) to UVCDeviceInfo."""
    if isinstance(device, UVCDeviceInfo):
        return device
    devices = discover_uvc_devices(platform_name=platform_name)
    if not devices:
        raise DeviceNotFoundError("No video capture devices detected")

    if device is None:
        # Prefer physical camera over virtual cameras like OBS Virtual Camera / NVIDIA Broadcast
        for dev in devices:
            lower = dev.name.lower()
            if "virtual" not in lower and "broadcast" not in lower and "powertoys" not in lower:
                return dev
        return devices[0]

    needle = device.lower()
    for dev in devices:
        if dev.name.lower() == needle or dev.device_id.lower() == needle:
            return dev
    for dev in devices:
        if needle in dev.name.lower() or needle in dev.device_id.lower():
            return dev
    raise DeviceNotFoundError(f"Camera {device!r} not found among detected devices")


def create_uvc_controller(
    device: str | UVCDeviceInfo | None = None,
    *,
    default_settle_ms: int = 350,
    platform_name: str | None = None,
) -> UVCController:
    """Create the appropriate OS-specific UVCController for a device."""
    plat = platform_name or sys.platform
    info = resolve_device(device, platform_name=plat)
    if plat == "win32":
        return DirectShowUVCController(info, default_settle_ms=default_settle_ms)
    return V4L2UVCController(info, default_settle_ms=default_settle_ms)
