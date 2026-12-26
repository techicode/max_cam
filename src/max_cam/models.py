"""Pydantic v2 schemas for UVC controls, decoding parity, OBS filters, and profiles."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class ColorRange(StrEnum):
    """Target luma/chroma range matching OBS source configuration."""

    PARTIAL = "partial"
    FULL = "full"


class PixelFormat(StrEnum):
    """Preferred webcam stream pixel format."""

    MJPEG = "mjpeg"
    YUY2 = "yuyv422"


class ColorSpace(StrEnum):
    """Color matrix standard enforced for OBS parity."""

    BT709 = "bt709"


class ColorStyle(StrEnum):
    """Supported subtle LUT calibration presets."""

    NEUTRAL = "neutral"
    WARM_NATURAL = "warm_natural"
    FILMIC = "filmic"


class UVCControlName(StrEnum):
    """Standard UVC camera and video processing controls."""

    # Optimizable hardware sensor controls
    FOCUS = "focus"
    WHITE_BALANCE = "white_balance"
    EXPOSURE = "exposure"
    GAIN = "gain"

    # Digital post-processing controls (kept at factory neutral during calibration)
    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"
    SATURATION = "saturation"
    SHARPNESS = "sharpness"
    BACKLIGHT_COMPENSATION = "backlight_compensation"

    # Automatic modes (disabled during manual calibration)
    AUTO_EXPOSURE = "auto_exposure"
    AUTO_WHITE_BALANCE = "auto_white_balance"
    AUTO_FOCUS = "auto_focus"
    LOW_LIGHT_COMPENSATION = "low_light_compensation"


class UVCDeviceInfo(BaseModel):
    """Metadata describing a discovered video/UVC device."""

    model_config = ConfigDict(frozen=True)

    device_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    alternative_name: str | None = None


class UVCControlSpec(BaseModel):
    """Dynamically discovered range specification for a single UVC control."""

    model_config = ConfigDict(frozen=True)

    name: UVCControlName
    min_value: int
    max_value: int
    step: int = Field(default=1, ge=1)
    default: int
    supports_auto: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> UVCControlSpec:
        if self.min_value > self.max_value:
            raise ValueError(
                f"{self.name.value}: min_value ({self.min_value}) > max_value ({self.max_value})"
            )
        if not (self.min_value <= self.default <= self.max_value):
            raise ValueError(
                f"{self.name.value}: default ({self.default}) outside "
                f"[{self.min_value}, {self.max_value}]"
            )
        return self

    def clamp_and_snap(self, value: int) -> int:
        """Clamp a value to [min_value, max_value] and align to the nearest step."""
        clamped = max(self.min_value, min(self.max_value, int(value)))
        offset = clamped - self.min_value
        snapped_offset = round(offset / self.step) * self.step
        snapped = self.min_value + snapped_offset
        return max(self.min_value, min(self.max_value, snapped))

    def contains(self, value: int) -> bool:
        """Return True if value lies within [min_value, max_value]."""
        return self.min_value <= value <= self.max_value


class UVCControlState(BaseModel):
    """Observed or target value and auto flag for a UVC control."""

    model_config = ConfigDict(frozen=True)

    value: int
    is_auto: bool = False


class UVCSettings(BaseModel):
    """Desired UVC hardware settings and stabilization timing."""

    controls: dict[UVCControlName, UVCControlState] = Field(default_factory=dict)
    settle_ms: int = Field(default=350, ge=0, le=5000)


class DecodeSettings(BaseModel):
    """Explicit PyAV/FFmpeg capture and YUV->RGB conversion settings matching OBS."""

    width: int = Field(default=1920, ge=160)
    height: int = Field(default=1080, ge=120)
    fps: int = Field(default=30, ge=1, le=240)
    pixel_format: PixelFormat = PixelFormat.MJPEG
    color_space: ColorSpace = ColorSpace.BT709
    color_range: ColorRange = ColorRange.PARTIAL


class OBSFilterSettings(BaseModel):
    """Conservative OBS filter settings matching clean-room Python preview."""

    lut_amount: float = Field(default=1.0, ge=0.0, le=1.0)
    sharpen: float = Field(default=0.10, ge=0.0, le=0.25)


class UVCSnapshot(BaseModel):
    """Point-in-time backup of UVC hardware controls for safe rollback."""

    device_id: str = Field(min_length=1)
    device_name: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    captured_at: datetime = Field(default_factory=utc_now)
    controls: dict[UVCControlName, UVCControlState]
    specs: dict[UVCControlName, UVCControlSpec] = Field(default_factory=dict)


class ProfileConfig(BaseModel):
    """Complete lighting-scenario calibration profile ready for OBS or UVC re-application."""

    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    device_id: str = Field(min_length=1)
    device_name: str = Field(min_length=1)
    style: ColorStyle = ColorStyle.NEUTRAL
    uvc_settings: UVCSettings
    decode_settings: DecodeSettings = Field(default_factory=DecodeSettings)
    lut_path: str | None = None
    obs_filter_settings: OBSFilterSettings = Field(default_factory=OBSFilterSettings)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("lut_path")
    @classmethod
    def _validate_lut_path(cls, value: str | None) -> str | None:
        if value is not None and not value.lower().endswith(".cube"):
            raise ValueError("lut_path must point to a .cube file")
        return value
