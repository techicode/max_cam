"""Hardware-free tests for Windows DirectShow COM, Linux v4l2-ctl, and UVC factory."""

from __future__ import annotations

import subprocess

import pytest

from max_cam.exceptions import DeviceNotFoundError, UVCControlError
from max_cam.models import UVCControlName, UVCDeviceInfo
from max_cam.uvc import (
    DirectShowUVCController,
    V4L2UVCController,
    create_uvc_controller,
    parse_v4l2_ctrls_output,
    resolve_device,
)
from max_cam.uvc.windows_dshow import (
    DSHOW_FLAGS_AUTO,
    DSHOW_FLAGS_MANUAL,
    DirectShowDeviceBinding,
)


class _FakeCOMPropInterface:
    def __init__(self, ranges: dict[int, tuple[int, int, int, int, int]]) -> None:
        self._ranges = ranges
        self._values: dict[int, tuple[int, int]] = {
            prop: (
                spec[3],
                DSHOW_FLAGS_AUTO if (spec[4] & DSHOW_FLAGS_AUTO) else DSHOW_FLAGS_MANUAL,
            )
            for prop, spec in ranges.items()
        }

    def GetRange(self, prop: int) -> tuple[int, int, int, int, int]:
        if prop not in self._ranges:
            raise OSError("Unsupported COM property")
        return self._ranges[prop]

    def Get(self, prop: int) -> tuple[int, int]:
        return self._values[prop]

    def Set(self, prop: int, value: int, flags: int) -> None:
        self._values[prop] = (value, flags)


def test_directshow_uvc_controller_dynamic_discovery_and_manual_flags() -> None:
    """DirectShowUVCController discovers ranges dynamically and toggles Auto/Manual."""
    cam_ctrl = _FakeCOMPropInterface(
        {
            4: (-11, -2, 1, -5, DSHOW_FLAGS_AUTO | DSHOW_FLAGS_MANUAL),  # Exposure
            6: (0, 250, 5, 0, DSHOW_FLAGS_AUTO | DSHOW_FLAGS_MANUAL),    # Focus
        }
    )
    proc_amp = _FakeCOMPropInterface(
        {
            0: (0, 255, 1, 128, DSHOW_FLAGS_MANUAL),                     # Brightness
            7: (2000, 6500, 10, 4000, DSHOW_FLAGS_AUTO | DSHOW_FLAGS_MANUAL),  # WB
            9: (0, 255, 1, 0, DSHOW_FLAGS_MANUAL),                       # Gain
        }
    )
    released = False

    def _release() -> None:
        nonlocal released
        released = True

    binding = DirectShowDeviceBinding(
        info=UVCDeviceInfo(device_id="usb-c920", name="HD Pro Webcam C920", backend="dshow"),
        camera_control=cam_ctrl,
        video_proc_amp=proc_amp,
        release_fn=_release,
    )

    with DirectShowUVCController(
        "HD Pro Webcam C920",
        default_settle_ms=0,
        binder=lambda _: binding,
    ) as ctrl:
        specs = ctrl.get_specs()
        assert specs[UVCControlName.WHITE_BALANCE].min_value == 2000
        assert specs[UVCControlName.FOCUS].step == 5
        assert specs[UVCControlName.EXPOSURE].supports_auto
        assert not specs[UVCControlName.GAIN].supports_auto

        ctrl.reset_to_clean_manual()
        assert not ctrl.get_control(UVCControlName.EXPOSURE).is_auto
        assert not ctrl.get_control(UVCControlName.WHITE_BALANCE).is_auto
        assert ctrl.get_control(UVCControlName.BRIGHTNESS).value == 128

        applied = ctrl.set_control(UVCControlName.FOCUS, 47, is_auto=False)
        assert applied.value == 45
        assert not applied.is_auto

        with pytest.raises(UVCControlError):
            ctrl.get_control(UVCControlName.SATURATION)

    assert released


def test_v4l2_parse_and_controller_commands() -> None:
    """V4L2UVCController parses --list-ctrls output and executes --get-ctrl / --set-ctrl."""
    sample_ctrls = (
        "                     brightness 0x00980900 (int)    "
        ": min=0 max=255 step=1 default=128 value=140\n"
        "                  auto_exposure 0x009a0901 (menu)   "
        ": min=0 max=3 default=3 value=3\n"
        "         exposure_time_absolute 0x009a0902 (int)    "
        ": min=3 max=2047 step=1 default=250 value=250\n"
        "     white_balance_automatic    0x0098090c (bool)   : default=1 value=1\n"
        "      white_balance_temperature 0x0098091a (int)    "
        ": min=2000 max=6500 step=10 default=4000 value=4200\n"
        "                 focus_absolute 0x009a090a (int)    "
        ": min=0 max=250 step=5 default=0 value=30\n"
        "     focus_automatic_continuous 0x009a090c (bool)   : default=1 value=1\n"
        "                           gain 0x00980913 (int)    "
        ": min=0 max=255 step=1 default=0 value=12\n"
    )
    parsed = parse_v4l2_ctrls_output(sample_ctrls)
    assert parsed[UVCControlName.FOCUS].spec.step == 5
    assert parsed[UVCControlName.WHITE_BALANCE].spec.min_value == 2000
    assert parsed[UVCControlName.AUTO_WHITE_BALANCE].spec.max_value == 1

    calls: list[list[str]] = []

    def _fake_runner(args: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if "--list-ctrls" in args:
            return subprocess.CompletedProcess(args, 0, stdout=sample_ctrls, stderr="")
        if any(a.startswith("--get-ctrl=") for a in args):
            return subprocess.CompletedProcess(args, 0, stdout="focus_absolute: 30\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    with V4L2UVCController("/dev/video0", default_settle_ms=0, runner=_fake_runner) as ctrl:
        assert ctrl.get_control(UVCControlName.FOCUS).value == 30
        res = ctrl.set_control(UVCControlName.FOCUS, 42)
        assert res.value == 40
        assert any("--set-ctrl=focus_absolute=40" in c for c in calls)


def test_uvc_factory_prefers_physical_camera_and_dispatches_by_os(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_device skips virtual cameras by default and create_uvc_controller picks OS class."""
    devs = [
        UVCDeviceInfo(device_id="obs", name="OBS Virtual Camera", backend="dshow"),
        UVCDeviceInfo(device_id="c920", name="HD Pro Webcam C920", backend="dshow"),
    ]
    monkeypatch.setattr("max_cam.uvc.factory.discover_uvc_devices", lambda **_: devs)

    picked = resolve_device(None, platform_name="win32")
    assert picked.name == "HD Pro Webcam C920"

    win_ctrl = create_uvc_controller("c920", platform_name="win32")
    assert isinstance(win_ctrl, DirectShowUVCController)

    lin_ctrl = create_uvc_controller("c920", platform_name="linux")
    assert isinstance(lin_ctrl, V4L2UVCController)

    with pytest.raises(DeviceNotFoundError):
        resolve_device("NonExistent", platform_name="win32")
