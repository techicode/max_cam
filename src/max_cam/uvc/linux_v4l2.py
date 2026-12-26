"""Linux v4l2-ctl backend for dynamic UVC camera control."""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass

from max_cam.exceptions import DeviceNotFoundError, UVCControlError
from max_cam.models import (
    UVCControlName,
    UVCControlSpec,
    UVCControlState,
    UVCDeviceInfo,
)
from max_cam.uvc.base import UVCController

_V4L2_CTRL_RE = re.compile(
    r"^\s*(?P<name>[a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s*\((?P<kind>[a-z]+)\)\s*:\s*(?P<rest>.*)$"
)
_KV_INT_RE = re.compile(r"(min|max|step|default|value)=(-?\d+)")

# Map standard Linux V4L2 control names to UVCControlName
_V4L2_NAME_TO_UVC: dict[str, UVCControlName] = {
    "focus_absolute": UVCControlName.FOCUS,
    "white_balance_temperature": UVCControlName.WHITE_BALANCE,
    "exposure_time_absolute": UVCControlName.EXPOSURE,
    "exposure_absolute": UVCControlName.EXPOSURE,
    "gain": UVCControlName.GAIN,
    "brightness": UVCControlName.BRIGHTNESS,
    "contrast": UVCControlName.CONTRAST,
    "saturation": UVCControlName.SATURATION,
    "sharpness": UVCControlName.SHARPNESS,
    "backlight_compensation": UVCControlName.BACKLIGHT_COMPENSATION,
    "auto_exposure": UVCControlName.AUTO_EXPOSURE,
    "exposure_auto": UVCControlName.AUTO_EXPOSURE,
    "white_balance_automatic": UVCControlName.AUTO_WHITE_BALANCE,
    "white_balance_temperature_auto": UVCControlName.AUTO_WHITE_BALANCE,
    "focus_automatic_continuous": UVCControlName.AUTO_FOCUS,
    "focus_auto": UVCControlName.AUTO_FOCUS,
    "exposure_dynamic_framerate": UVCControlName.LOW_LIGHT_COMPENSATION,
}


@dataclass(frozen=True, slots=True)
class ParsedV4L2Control:
    """Single parsed control row from `v4l2-ctl --list-ctrls`."""

    v4l2_name: str
    kind: str
    spec: UVCControlSpec
    value: int


def parse_v4l2_ctrls_output(output: str) -> dict[UVCControlName, ParsedV4L2Control]:
    """Parse `v4l2-ctl --list-ctrls` text into mapped UVCControlSpec + current values."""
    parsed: dict[UVCControlName, ParsedV4L2Control] = {}
    for line in output.splitlines():
        match = _V4L2_CTRL_RE.match(line)
        if not match:
            continue
        v4l2_name = match.group("name")
        kind = match.group("kind")
        rest = match.group("rest")
        uvc_name = _V4L2_NAME_TO_UVC.get(v4l2_name)
        if uvc_name is None:
            continue

        kv = {k: int(v) for k, v in _KV_INT_RE.findall(rest)}
        if kind == "bool":
            min_v, max_v, step_v = 0, 1, 1
            default_v = kv.get("default", 0)
            val = kv.get("value", default_v)
        else:
            if "min" not in kv or "max" not in kv:
                continue
            min_v = kv["min"]
            max_v = kv["max"]
            step_v = max(1, kv.get("step", 1))
            default_v = max(min_v, min(max_v, kv.get("default", min_v)))
            val = kv.get("value", default_v)

        spec = UVCControlSpec(
            name=uvc_name,
            min_value=min_v,
            max_value=max_v,
            step=step_v,
            default=default_v,
            supports_auto=False,
        )
        parsed[uvc_name] = ParsedV4L2Control(
            v4l2_name=v4l2_name,
            kind=kind,
            spec=spec,
            value=val,
        )
    return parsed


def _default_runner(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=5)


class V4L2UVCController(UVCController):
    """Linux `v4l2-ctl` implementation of UVCController."""

    def __init__(
        self,
        device: str | UVCDeviceInfo = "/dev/video0",
        *,
        default_settle_ms: int = 350,
        runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        super().__init__(default_settle_ms=default_settle_ms)
        if isinstance(device, UVCDeviceInfo):
            self._device_path = device.alternative_name or device.device_id
            self._info = device
        else:
            self._device_path = device
            self._info = UVCDeviceInfo(device_id=device, name=device, backend="v4l2")
        self._runner = runner or _default_runner
        self._controls: dict[UVCControlName, ParsedV4L2Control] | None = None

    @property
    def device_info(self) -> UVCDeviceInfo:
        return self._info

    def open(self) -> None:
        self._refresh_controls()

    def close(self) -> None:
        self._controls = None

    def _refresh_controls(self) -> dict[UVCControlName, ParsedV4L2Control]:
        try:
            proc = self._runner(["v4l2-ctl", "-d", self._device_path, "--list-ctrls"])
        except OSError as exc:
            raise UVCControlError(f"v4l2-ctl unavailable: {exc}") from exc
        if proc.returncode != 0:
            raise DeviceNotFoundError(
                f"Failed querying v4l2-ctl for {self._device_path}: {proc.stderr.strip()}"
            )
        self._controls = parse_v4l2_ctrls_output(proc.stdout)
        return self._controls

    def _require_controls(self) -> dict[UVCControlName, ParsedV4L2Control]:
        if self._controls is None:
            raise UVCControlError("V4L2UVCController must be opened before accessing controls")
        return self._controls

    def get_specs(self) -> dict[UVCControlName, UVCControlSpec]:
        ctrls = self._require_controls()
        return {name: entry.spec for name, entry in ctrls.items()}

    def get_control(self, control: UVCControlName) -> UVCControlState:
        ctrls = self._require_controls()
        if control not in ctrls:
            raise UVCControlError(f"Unsupported control on v4l2: {control.value}")
        entry = ctrls[control]
        proc = self._runner(
            ["v4l2-ctl", "-d", self._device_path, f"--get-ctrl={entry.v4l2_name}"]
        )
        if proc.returncode != 0:
            raise UVCControlError(f"Failed getting {entry.v4l2_name}: {proc.stderr.strip()}")
        match = re.search(r":\s*(-?\d+)", proc.stdout)
        val = int(match.group(1)) if match else entry.value
        return UVCControlState(value=val, is_auto=False)

    def set_control(
        self,
        control: UVCControlName,
        value: int,
        *,
        is_auto: bool = False,
        settle_ms: int | None = None,
    ) -> UVCControlState:
        _ = is_auto
        ctrls = self._require_controls()
        if control not in ctrls:
            raise UVCControlError(f"Unsupported control on v4l2: {control.value}")
        entry = ctrls[control]
        snapped = entry.spec.clamp_and_snap(value)
        proc = self._runner(
            ["v4l2-ctl", "-d", self._device_path, f"--set-ctrl={entry.v4l2_name}={snapped}"]
        )
        if proc.returncode != 0:
            raise UVCControlError(
                f"Failed setting {entry.v4l2_name}={snapped}: {proc.stderr.strip()}"
            )
        ctrls[control] = ParsedV4L2Control(
            v4l2_name=entry.v4l2_name,
            kind=entry.kind,
            spec=entry.spec,
            value=snapped,
        )
        wait_ms = self._default_settle_ms if settle_ms is None else max(0, settle_ms)
        if wait_ms > 0:
            time.sleep(wait_ms / 1000.0)
        return UVCControlState(value=snapped, is_auto=False)
