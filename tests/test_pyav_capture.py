"""Unit tests for PyAVFrameProvider (Rec.709, Partial/Full, flush, busy lock, parsing)."""

from __future__ import annotations

from typing import Any

import av
import numpy as np
import pytest

from max_cam.capture import (
    PyAVFrameProvider,
    parse_ffmpeg_dshow_devices,
    parse_v4l2_devices,
)
from max_cam.exceptions import CameraBusyError, DeviceNotFoundError
from max_cam.models import ColorRange, DecodeSettings, PixelFormat


class _FakeContainer:
    def __init__(self, frames: list[av.VideoFrame]) -> None:
        self._frames = frames
        self.closed = False

    def decode(self, video: int = 0) -> Any:
        _ = video
        return iter(self._frames)

    def close(self) -> None:
        self.closed = True


def _make_yuv_frame(y_val: int = 16) -> av.VideoFrame:
    frame = av.VideoFrame(32, 24, "yuv420p")
    y_plane = np.full((24, 32), y_val, dtype=np.uint8)
    u_plane = np.full((12, 16), 128, dtype=np.uint8)
    v_plane = np.full((12, 16), 128, dtype=np.uint8)
    frame.planes[0].update(y_plane)
    frame.planes[1].update(u_plane)
    frame.planes[2].update(v_plane)
    return frame


def test_parse_ffmpeg_dshow_and_v4l2_devices() -> None:
    """Device parsers extract video names and alternative paths cleanly."""
    dshow_log = """
[in#0 @ 0x1] "HD Pro Webcam C920" (video)
[in#0 @ 0x1]   Alternative name "@device_pnp_\\\\?\\usb#vid_046d&pid_082d#global"
[in#0 @ 0x1] "PowerToys VideoConference Mute" (none)
[in#0 @ 0x1] "Microphone (HD Pro Webcam C920)" (audio)
"""
    dshow_devs = parse_ffmpeg_dshow_devices(dshow_log)
    assert len(dshow_devs) == 1
    assert dshow_devs[0].name == "HD Pro Webcam C920"
    assert dshow_devs[0].backend == "dshow"
    assert dshow_devs[0].alternative_name is not None

    v4l2_log = """
HD Pro Webcam C920 (usb-0000:00:14.0-1):
\t/dev/video0
\t/dev/video1
"""
    v4l2_devs = parse_v4l2_devices(v4l2_log)
    assert len(v4l2_devs) == 1
    assert v4l2_devs[0].device_id == "/dev/video0"
    assert v4l2_devs[0].backend == "v4l2"


def test_pyav_provider_enforces_rec709_partial_vs_full_and_mjpeg_options() -> None:
    """PyAVFrameProvider passes MJPEG options and converts Rec.709 Partial vs Full distinctly."""
    recorded: list[tuple[str, str, dict[str, str]]] = []

    def _fake_open(source: str, *, format: str, options: dict[str, str]) -> _FakeContainer:
        recorded.append((source, format, options))
        return _FakeContainer([_make_yuv_frame(y_val=16), _make_yuv_frame(y_val=200)])

    partial_cfg = DecodeSettings(
        width=1920,
        height=1080,
        fps=30,
        pixel_format=PixelFormat.MJPEG,
        color_range=ColorRange.PARTIAL,
    )
    with PyAVFrameProvider(
        "HD Pro Webcam C920",
        decode_settings=partial_cfg,
        backend="dshow",
        open_fn=_fake_open,
    ) as prov:
        f_partial = prov.read_frame()
        assert f_partial.rgb.shape == (24, 32, 3)
        assert f_partial.rgb.dtype == np.uint8
        # In Partial (MPEG) range, Y=16 maps to black [0, 0, 0]
        assert int(np.mean(f_partial.rgb)) <= 2

    assert recorded[0][0] == "video=HD Pro Webcam C920"
    assert recorded[0][1] == "dshow"
    assert recorded[0][2]["vcodec"] == "mjpeg"
    assert recorded[0][2]["video_size"] == "1920x1080"

    full_cfg = DecodeSettings(color_range=ColorRange.FULL)
    with PyAVFrameProvider(
        "/dev/video0",
        decode_settings=full_cfg,
        backend="v4l2",
        open_fn=_fake_open,
    ) as prov_full:
        f_full = prov_full.read_frame()
        # In Full (JPEG) range, Y=16 stays lifted (~16) above Partial [0]
        assert int(np.mean(f_full.rgb)) >= 12
        assert prov_full.flush_buffer(5) == 1

    assert recorded[1][1] == "v4l2"
    assert recorded[1][2]["input_format"] == "mjpeg"


def test_pyav_provider_busy_and_missing_device_errors() -> None:
    """PyAVFrameProvider raises CameraBusyError when locked and DeviceNotFoundError otherwise."""
    def _busy_open(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise OSError("Device or resource busy: could not open video device")

    def _missing_open(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise OSError("No such device")

    with pytest.raises(CameraBusyError):
        PyAVFrameProvider("C920", backend="dshow", open_fn=_busy_open).open()

    with pytest.raises(DeviceNotFoundError):
        PyAVFrameProvider("Missing", backend="dshow", open_fn=_missing_open).open()
