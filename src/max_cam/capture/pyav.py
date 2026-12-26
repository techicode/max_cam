"""PyAV (FFmpeg) webcam capture enforcing MJPEG, Rec.709, and explicit Partial/Full range."""

from __future__ import annotations

import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import av
import numpy as np
from av.video.reformatter import ColorRange as AVColorRange
from av.video.reformatter import Colorspace as AVColorspace
from av.video.reformatter import VideoReformatter

from max_cam.capture.base import CapturedFrame, FrameProvider
from max_cam.exceptions import CameraBusyError, DeviceNotFoundError
from max_cam.models import (
    ColorRange,
    DecodeSettings,
    PixelFormat,
    UVCDeviceInfo,
)

_DSHOW_VIDEO_RE = re.compile(r'"([^"]+)"\s+\(video\)')
_DSHOW_ALT_RE = re.compile(r'Alternative name\s+"([^"]+)"')
_BUSY_INDICATORS = (
    "busy",
    "in use",
    "already",
    "cannot open",
    "could not open",
    "permission",
    "access is denied",
    "resource temporarily unavailable",
    "ebusy",
)


def parse_ffmpeg_dshow_devices(output: str) -> list[UVCDeviceInfo]:
    """Parse video capture devices from `ffmpeg -list_devices true -f dshow -i dummy`."""
    devices: list[UVCDeviceInfo] = []
    lines = output.splitlines()
    for idx, line in enumerate(lines):
        match = _DSHOW_VIDEO_RE.search(line)
        if not match:
            continue
        name = match.group(1)
        alt_name: str | None = None
        for lookahead in lines[idx + 1 : idx + 3]:
            alt_match = _DSHOW_ALT_RE.search(lookahead)
            if alt_match:
                alt_name = alt_match.group(1)
                break
        devices.append(
            UVCDeviceInfo(
                device_id=alt_name or name,
                name=name,
                backend="dshow",
                alternative_name=alt_name,
            )
        )
    return devices


def parse_v4l2_devices(output: str) -> list[UVCDeviceInfo]:
    """Parse video devices from `v4l2-ctl --list-devices` output."""
    devices: list[UVCDeviceInfo] = []
    current_name: str | None = None
    for raw in output.splitlines():
        if not raw.strip():
            current_name = None
            continue
        if not raw.startswith((" ", "\t")):
            current_name = raw.rstrip(":").strip()
        elif current_name and raw.strip().startswith("/dev/video"):
            dev_path = raw.strip()
            devices.append(
                UVCDeviceInfo(
                    device_id=dev_path,
                    name=current_name,
                    backend="v4l2",
                    alternative_name=dev_path,
                )
            )
            current_name = None
    return devices


def list_av_video_devices(*, platform_name: str | None = None) -> list[UVCDeviceInfo]:
    """Discover physical video capture devices for the current OS."""
    plat = platform_name or sys.platform
    if plat == "win32":
        try:
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                capture_output=True,
                text=True,
                check=False,
                timeout=8,
            )
        except OSError:
            return []
        return parse_ffmpeg_dshow_devices((proc.stdout or "") + "\n" + (proc.stderr or ""))

    try:
        proc = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except OSError:
        return [
            UVCDeviceInfo(device_id=str(p), name=p.name, backend="v4l2")
            for p in sorted(Path("/dev").glob("video*"))
        ]
    return parse_v4l2_devices((proc.stdout or "") + "\n" + (proc.stderr or ""))


def _default_av_backend(platform_name: str | None = None) -> str:
    plat = platform_name or sys.platform
    return "dshow" if plat == "win32" else "v4l2"


def _build_av_open_args(
    device: str | UVCDeviceInfo,
    decode: DecodeSettings,
    backend: str,
) -> tuple[str, dict[str, str]]:
    dev_str = device.name if isinstance(device, UVCDeviceInfo) else device
    options: dict[str, str] = {
        "video_size": f"{decode.width}x{decode.height}",
        "framerate": str(decode.fps),
    }
    if backend == "dshow":
        source = dev_str if dev_str.startswith("video=") else f"video={dev_str}"
        if decode.pixel_format is PixelFormat.MJPEG:
            options["vcodec"] = "mjpeg"
        options["rtbufsize"] = "64M"
        return source, options

    # Linux v4l2
    if decode.pixel_format is PixelFormat.MJPEG:
        options["input_format"] = "mjpeg"
    return dev_str, options


class PyAVFrameProvider(FrameProvider):
    """Standalone PyAV/FFmpeg frame provider with Rec.709 and Partial/Full parity."""

    def __init__(
        self,
        device: str | UVCDeviceInfo,
        decode_settings: DecodeSettings | None = None,
        *,
        backend: str | None = None,
        open_fn: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(decode_settings=decode_settings)
        self._device = device
        self._backend = backend or _default_av_backend()
        self._open_fn = open_fn or av.open
        self._reformatter = VideoReformatter()
        self._container: Any | None = None
        self._frame_iter: Iterator[Any] | None = None

    @property
    def backend(self) -> str:
        """FFmpeg input demuxer backend (`dshow` or `v4l2`)."""
        return self._backend

    def open(self) -> None:
        source, options = _build_av_open_args(
            self._device,
            self.decode_settings,
            self._backend,
        )
        try:
            self._container = self._open_fn(source, format=self._backend, options=options)
            self._frame_iter = self._container.decode(video=0)
        except Exception as exc:
            msg = str(exc).lower()
            if any(token in msg for token in _BUSY_INDICATORS):
                raise CameraBusyError(
                    f"Camera {source!r} is busy or locked by another process (close OBS): {exc}"
                ) from exc
            raise DeviceNotFoundError(
                f"Failed to open camera {source!r} via {self._backend}: {exc}"
            ) from exc

    def close(self) -> None:
        self._frame_iter = None
        if self._container is not None:
            try:
                self._container.close()
            finally:
                self._container = None

    def _reformat_to_rgb24(self, frame: Any) -> np.ndarray:
        src_range = (
            AVColorRange.MPEG
            if self.decode_settings.color_range is ColorRange.PARTIAL
            else AVColorRange.JPEG
        )
        reformatted = self._reformatter.reformat(
            frame,
            format="rgb24",
            src_colorspace=AVColorspace.ITU709,
            dst_colorspace=AVColorspace.ITU709,
            src_color_range=src_range,
            dst_color_range=AVColorRange.JPEG,
        )
        arr = reformatted.to_ndarray(format="rgb24")
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def read_frame(self) -> CapturedFrame:
        if self._container is None or self._frame_iter is None:
            raise CameraBusyError("PyAVFrameProvider is not open")
        try:
            frame = next(self._frame_iter)
        except StopIteration as exc:
            raise CameraBusyError("Camera stream ended unexpectedly") from exc
        rgb = self._reformat_to_rgb24(frame)
        ts = float(frame.time) if getattr(frame, "time", None) is not None else time.monotonic()
        return CapturedFrame(
            rgb=rgb,
            timestamp_s=ts,
            decode_settings=self.decode_settings,
        )

    def flush_buffer(self, count: int = 4) -> int:
        if self._container is None or self._frame_iter is None:
            raise CameraBusyError("PyAVFrameProvider is not open")
        discarded = 0
        for _ in range(max(0, count)):
            try:
                next(self._frame_iter)
                discarded += 1
            except StopIteration:
                break
        return discarded
