"""Unit tests for Pydantic schemas and domain exceptions."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from max_cam.exceptions import (
    CalibrationError,
    CameraBusyError,
    DeviceNotFoundError,
    MaxCamError,
    OBSIntegrationError,
    ProfileError,
    UVCControlError,
)
from max_cam.models import (
    ColorRange,
    ColorSpace,
    ColorStyle,
    DecodeSettings,
    OBSFilterSettings,
    PixelFormat,
    ProfileConfig,
    UVCControlName,
    UVCControlSpec,
    UVCControlState,
    UVCSettings,
    UVCSnapshot,
)


def test_exception_hierarchy() -> None:
    """All domain exceptions inherit from MaxCamError."""
    for exc_cls in (
        CameraBusyError,
        DeviceNotFoundError,
        UVCControlError,
        ProfileError,
        CalibrationError,
        OBSIntegrationError,
    ):
        assert issubclass(exc_cls, MaxCamError)


def test_uvc_control_spec_validation_and_step_snapping() -> None:
    """UVCControlSpec enforces bounds and snaps values to valid hardware steps."""
    spec = UVCControlSpec(
        name=UVCControlName.WHITE_BALANCE,
        min_value=2800,
        max_value=6500,
        step=100,
        default=4000,
        supports_auto=True,
    )
    assert spec.contains(4000)
    assert not spec.contains(2700)
    assert spec.clamp_and_snap(1000) == 2800
    assert spec.clamp_and_snap(9000) == 6500
    assert spec.clamp_and_snap(4340) == 4300
    assert spec.clamp_and_snap(4360) == 4400

    with pytest.raises(ValidationError):
        UVCControlSpec(
            name=UVCControlName.GAIN,
            min_value=10,
            max_value=5,
            default=7,
        )

    with pytest.raises(ValidationError):
        UVCControlSpec(
            name=UVCControlName.GAIN,
            min_value=0,
            max_value=255,
            default=300,
        )


def test_decode_settings_defaults_enforce_obs_parity() -> None:
    """DecodeSettings defaults match OBS 1080p30 MJPEG Rec.709 Partial contract."""
    decode = DecodeSettings()
    assert decode.width == 1920
    assert decode.height == 1080
    assert decode.fps == 30
    assert decode.pixel_format is PixelFormat.MJPEG
    assert decode.color_space is ColorSpace.BT709
    assert decode.color_range is ColorRange.PARTIAL


def test_obs_filter_settings_bounds() -> None:
    """OBSFilterSettings constrains LUT amount and conservative sharpen bounds."""
    obs = OBSFilterSettings()
    assert obs.lut_amount == 1.0
    assert obs.sharpen == 0.10

    with pytest.raises(ValidationError):
        OBSFilterSettings(sharpen=0.5)

    with pytest.raises(ValidationError):
        OBSFilterSettings(lut_amount=1.2)


def test_profile_config_json_roundtrip_and_validation() -> None:
    """ProfileConfig validates names/lut_path and round-trips cleanly via JSON."""
    profile = ProfileConfig(
        name="dia_oficina",
        device_id="usb-046d-082d",
        device_name="HD Pro Webcam C920",
        style=ColorStyle.WARM_NATURAL,
        uvc_settings=UVCSettings(
            settle_ms=350,
            controls={
                UVCControlName.EXPOSURE: UVCControlState(value=-5, is_auto=False),
                UVCControlName.WHITE_BALANCE: UVCControlState(value=4800, is_auto=False),
            },
        ),
        decode_settings=DecodeSettings(color_range=ColorRange.FULL),
        lut_path="output/dia_oficina_20261226_180000.cube",
    )

    serialized = profile.model_dump_json()
    restored = ProfileConfig.model_validate_json(serialized)
    assert restored.name == "dia_oficina"
    assert restored.style is ColorStyle.WARM_NATURAL
    assert restored.decode_settings.color_range is ColorRange.FULL
    assert restored.uvc_settings.controls[UVCControlName.WHITE_BALANCE].value == 4800

    with pytest.raises(ValidationError):
        ProfileConfig(
            name="../bad_name",
            device_id="id",
            device_name="cam",
            uvc_settings=UVCSettings(),
        )

    with pytest.raises(ValidationError):
        ProfileConfig(
            name="valid",
            device_id="id",
            device_name="cam",
            uvc_settings=UVCSettings(),
            lut_path="not_a_cube.png",
        )


def test_uvc_snapshot_roundtrip() -> None:
    """UVCSnapshot serializes and deserializes control states and specs."""
    snap = UVCSnapshot(
        device_id="cam-1",
        device_name="C920",
        backend="mock",
        controls={UVCControlName.GAIN: UVCControlState(value=32, is_auto=False)},
        specs={
            UVCControlName.GAIN: UVCControlSpec(
                name=UVCControlName.GAIN,
                min_value=0,
                max_value=255,
                default=0,
            )
        },
    )
    restored = UVCSnapshot.model_validate_json(snap.model_dump_json())
    assert restored.controls[UVCControlName.GAIN].value == 32
    assert restored.specs[UVCControlName.GAIN].max_value == 255
