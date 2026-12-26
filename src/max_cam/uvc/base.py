"""Abstract UVC controller interface and shared safety helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

from max_cam.exceptions import UVCControlError
from max_cam.models import (
    UVCControlName,
    UVCControlSpec,
    UVCControlState,
    UVCDeviceInfo,
    UVCSettings,
    UVCSnapshot,
)

# Sensor controls optimized during Stage 1 hardware calibration.
OPTIMIZABLE_SENSOR_CONTROLS: tuple[UVCControlName, ...] = (
    UVCControlName.FOCUS,
    UVCControlName.WHITE_BALANCE,
    UVCControlName.EXPOSURE,
    UVCControlName.GAIN,
)

# Digital controls fixed at factory-neutral defaults to avoid 8-bit clipping/banding.
DIGITAL_NEUTRAL_CONTROLS: tuple[UVCControlName, ...] = (
    UVCControlName.BRIGHTNESS,
    UVCControlName.CONTRAST,
    UVCControlName.SATURATION,
    UVCControlName.SHARPNESS,
    UVCControlName.BACKLIGHT_COMPENSATION,
)

# Automatic camera loops disabled before physical calibration.
AUTO_MODE_CONTROLS: tuple[UVCControlName, ...] = (
    UVCControlName.AUTO_EXPOSURE,
    UVCControlName.AUTO_WHITE_BALANCE,
    UVCControlName.AUTO_FOCUS,
    UVCControlName.LOW_LIGHT_COMPENSATION,
)


class UVCController(ABC):
    """Hardware-agnostic interface for UVC webcam control."""

    def __init__(self, default_settle_ms: int = 350) -> None:
        if default_settle_ms < 0:
            raise ValueError("default_settle_ms must be >= 0")
        self._default_settle_ms = default_settle_ms

    @property
    def default_settle_ms(self) -> int:
        """Default stabilization delay in milliseconds after mutating a UVC control."""
        return self._default_settle_ms

    @property
    @abstractmethod
    def device_info(self) -> UVCDeviceInfo:
        """Metadata of the bound camera device."""

    @abstractmethod
    def open(self) -> None:
        """Acquire handle to the UVC control interface."""

    @abstractmethod
    def close(self) -> None:
        """Release handle to the UVC control interface."""

    def __enter__(self) -> UVCController:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @abstractmethod
    def get_specs(self) -> dict[UVCControlName, UVCControlSpec]:
        """Query dynamically supported UVC controls and their hardware min/max/step/default."""

    @abstractmethod
    def get_control(self, control: UVCControlName) -> UVCControlState:
        """Read the current value and auto flag of a UVC control."""

    @abstractmethod
    def set_control(
        self,
        control: UVCControlName,
        value: int,
        *,
        is_auto: bool = False,
        settle_ms: int | None = None,
    ) -> UVCControlState:
        """Set a UVC control value and wait for hardware stabilization."""

    def snapshot(self) -> UVCSnapshot:
        """Capture all supported UVC control states and specs for rollback."""
        specs = self.get_specs()
        controls: dict[UVCControlName, UVCControlState] = {}
        for name in specs:
            controls[name] = self.get_control(name)
        return UVCSnapshot(
            device_id=self.device_info.device_id,
            device_name=self.device_info.name,
            backend=self.device_info.backend,
            controls=controls,
            specs=specs,
        )

    def restore_snapshot(
        self,
        snapshot: UVCSnapshot,
        *,
        settle_ms: int | None = None,
    ) -> None:
        """Restore UVC controls from a saved snapshot (auto toggles first, then values)."""
        specs = self.get_specs()
        # Apply auto-mode toggles first so manual values stick when auto is disabled.
        ordered = sorted(
            snapshot.controls.items(),
            key=lambda item: 0 if item[0] in AUTO_MODE_CONTROLS else 1,
        )
        errors: list[str] = []
        for control, state in ordered:
            if control not in specs:
                continue
            try:
                self.set_control(
                    control,
                    state.value,
                    is_auto=state.is_auto,
                    settle_ms=settle_ms,
                )
            except UVCControlError as exc:
                errors.append(f"{control.value}: {exc}")
        if errors:
            raise UVCControlError("Failed to restore some UVC controls: " + "; ".join(errors))

    def apply_settings(self, settings: UVCSettings) -> None:
        """Apply a saved UVCSettings configuration onto the device."""
        specs = self.get_specs()
        ordered = sorted(
            settings.controls.items(),
            key=lambda item: 0 if item[0] in AUTO_MODE_CONTROLS else 1,
        )
        for control, state in ordered:
            if control not in specs:
                raise UVCControlError(f"Control {control.value!r} is not supported by device")
            target = specs[control].clamp_and_snap(state.value)
            self.set_control(
                control,
                target,
                is_auto=state.is_auto,
                settle_ms=settings.settle_ms,
            )

    def reset_to_clean_manual(
        self,
        *,
        settle_ms: int | None = None,
    ) -> dict[UVCControlName, UVCControlState]:
        """Disable automatic camera loops and set digital controls to factory defaults."""
        specs = self.get_specs()
        applied: dict[UVCControlName, UVCControlState] = {}

        for control in AUTO_MODE_CONTROLS:
            if control in specs:
                spec = specs[control]
                applied[control] = self.set_control(
                    control,
                    spec.min_value,
                    is_auto=False,
                    settle_ms=settle_ms,
                )

        # Ensure optimizable controls with hardware auto flags are explicitly switched to manual.
        for control in OPTIMIZABLE_SENSOR_CONTROLS:
            if control in specs and specs[control].supports_auto:
                current = self.get_control(control)
                if current.is_auto:
                    applied[control] = self.set_control(
                        control,
                        current.value,
                        is_auto=False,
                        settle_ms=settle_ms,
                    )

        for control in DIGITAL_NEUTRAL_CONTROLS:
            if control in specs:
                spec = specs[control]
                applied[control] = self.set_control(
                    control,
                    spec.default,
                    is_auto=False,
                    settle_ms=settle_ms,
                )

        return applied
