"""In-memory mock UVC controller simulating realistic Logitech C920 dynamic ranges."""

from __future__ import annotations

import time

from max_cam.exceptions import UVCControlError
from max_cam.models import (
    UVCControlName,
    UVCControlSpec,
    UVCControlState,
    UVCDeviceInfo,
)
from max_cam.uvc.base import UVCController


def default_c920_mock_specs() -> dict[UVCControlName, UVCControlSpec]:
    """Return realistic UVC control specifications modeled after a Logitech C920."""
    specs = [
        UVCControlSpec(
            name=UVCControlName.FOCUS,
            min_value=0,
            max_value=250,
            step=5,
            default=0,
            supports_auto=True,
        ),
        UVCControlSpec(
            name=UVCControlName.WHITE_BALANCE,
            min_value=2800,
            max_value=6500,
            step=10,
            default=4000,
            supports_auto=True,
        ),
        UVCControlSpec(
            name=UVCControlName.EXPOSURE,
            min_value=-11,
            max_value=-2,
            step=1,
            default=-5,
            supports_auto=True,
        ),
        UVCControlSpec(
            name=UVCControlName.GAIN,
            min_value=0,
            max_value=255,
            step=1,
            default=0,
            supports_auto=False,
        ),
        UVCControlSpec(
            name=UVCControlName.BRIGHTNESS,
            min_value=0,
            max_value=255,
            step=1,
            default=128,
        ),
        UVCControlSpec(
            name=UVCControlName.CONTRAST,
            min_value=0,
            max_value=255,
            step=1,
            default=128,
        ),
        UVCControlSpec(
            name=UVCControlName.SATURATION,
            min_value=0,
            max_value=255,
            step=1,
            default=128,
        ),
        UVCControlSpec(
            name=UVCControlName.SHARPNESS,
            min_value=0,
            max_value=255,
            step=1,
            default=128,
        ),
        UVCControlSpec(
            name=UVCControlName.BACKLIGHT_COMPENSATION,
            min_value=0,
            max_value=1,
            step=1,
            default=0,
        ),
        UVCControlSpec(
            name=UVCControlName.AUTO_EXPOSURE,
            min_value=0,
            max_value=1,
            step=1,
            default=1,
        ),
        UVCControlSpec(
            name=UVCControlName.AUTO_WHITE_BALANCE,
            min_value=0,
            max_value=1,
            step=1,
            default=1,
        ),
        UVCControlSpec(
            name=UVCControlName.AUTO_FOCUS,
            min_value=0,
            max_value=1,
            step=1,
            default=1,
        ),
        UVCControlSpec(
            name=UVCControlName.LOW_LIGHT_COMPENSATION,
            min_value=0,
            max_value=1,
            step=1,
            default=1,
        ),
    ]
    return {spec.name: spec for spec in specs}


class MockUVCController(UVCController):
    """Hardware-free UVCController supporting dynamic ranges, settle delays, and rollback."""

    def __init__(
        self,
        *,
        device_info: UVCDeviceInfo | None = None,
        specs: dict[UVCControlName, UVCControlSpec] | None = None,
        initial_state: dict[UVCControlName, UVCControlState] | None = None,
        default_settle_ms: int = 0,
        simulate_sleep: bool = False,
    ) -> None:
        super().__init__(default_settle_ms=default_settle_ms)
        self._device_info = device_info or UVCDeviceInfo(
            device_id="mock-c920-0",
            name="Mock HD Pro Webcam C920",
            backend="mock",
        )
        self._specs = dict(specs) if specs is not None else default_c920_mock_specs()
        self._state: dict[UVCControlName, UVCControlState] = {}
        for name, spec in self._specs.items():
            if initial_state and name in initial_state:
                self._state[name] = initial_state[name]
            else:
                self._state[name] = UVCControlState(
                    value=spec.default,
                    is_auto=spec.supports_auto,
                )
        self._simulate_sleep = simulate_sleep
        self._is_open = False
        self.settle_history_ms: list[int] = []

    @property
    def device_info(self) -> UVCDeviceInfo:
        """Metadata of the simulated camera device."""
        return self._device_info

    @property
    def is_open(self) -> bool:
        """Whether the mock UVC handle is currently open."""
        return self._is_open

    def open(self) -> None:
        self._is_open = True

    def close(self) -> None:
        self._is_open = False

    def _require_open(self) -> None:
        if not self._is_open:
            raise UVCControlError("MockUVCController must be opened before accessing controls")

    def get_specs(self) -> dict[UVCControlName, UVCControlSpec]:
        self._require_open()
        return dict(self._specs)

    def get_control(self, control: UVCControlName) -> UVCControlState:
        self._require_open()
        if control not in self._state:
            raise UVCControlError(f"Unsupported control: {control.value}")
        return self._state[control]

    def set_control(
        self,
        control: UVCControlName,
        value: int,
        *,
        is_auto: bool = False,
        settle_ms: int | None = None,
    ) -> UVCControlState:
        self._require_open()
        if control not in self._specs:
            raise UVCControlError(f"Unsupported control: {control.value}")
        spec = self._specs[control]
        if not spec.contains(value):
            raise UVCControlError(
                f"Value {value} out of bounds for {control.value} "
                f"[{spec.min_value}, {spec.max_value}]"
            )
        snapped = spec.clamp_and_snap(value)
        effective_auto = bool(is_auto and spec.supports_auto)
        new_state = UVCControlState(value=snapped, is_auto=effective_auto)
        self._state[control] = new_state

        wait_ms = self._default_settle_ms if settle_ms is None else max(0, settle_ms)
        self.settle_history_ms.append(wait_ms)
        if self._simulate_sleep and wait_ms > 0:
            time.sleep(wait_ms / 1000.0)
        return new_state
