"""Contract tests for abstract UVCController and FrameProvider interfaces."""

from __future__ import annotations

import numpy as np
import pytest

from max_cam.capture import CapturedFrame, FrameProvider
from max_cam.exceptions import UVCControlError
from max_cam.models import (
    DecodeSettings,
    UVCControlName,
    UVCControlSpec,
    UVCControlState,
    UVCDeviceInfo,
    UVCSettings,
)
from max_cam.uvc import (
    AUTO_MODE_CONTROLS,
    DIGITAL_NEUTRAL_CONTROLS,
    UVCController,
)


class _DummyUVC(UVCController):
    def __init__(self) -> None:
        super().__init__(default_settle_ms=0)
        self.opened = False
        self.closed = False
        self._specs = {
            UVCControlName.EXPOSURE: UVCControlSpec(
                name=UVCControlName.EXPOSURE,
                min_value=-11,
                max_value=-2,
                step=1,
                default=-5,
                supports_auto=True,
            ),
            UVCControlName.GAIN: UVCControlSpec(
                name=UVCControlName.GAIN,
                min_value=0,
                max_value=255,
                step=1,
                default=0,
            ),
            UVCControlName.BRIGHTNESS: UVCControlSpec(
                name=UVCControlName.BRIGHTNESS,
                min_value=0,
                max_value=255,
                step=1,
                default=128,
            ),
            UVCControlName.AUTO_EXPOSURE: UVCControlSpec(
                name=UVCControlName.AUTO_EXPOSURE,
                min_value=0,
                max_value=1,
                step=1,
                default=1,
            ),
        }
        self._state = {
            UVCControlName.EXPOSURE: UVCControlState(value=-4, is_auto=True),
            UVCControlName.GAIN: UVCControlState(value=64, is_auto=False),
            UVCControlName.BRIGHTNESS: UVCControlState(value=150, is_auto=False),
            UVCControlName.AUTO_EXPOSURE: UVCControlState(value=1, is_auto=False),
        }
        self.set_calls: list[tuple[UVCControlName, int, bool]] = []

    @property
    def device_info(self) -> UVCDeviceInfo:
        return UVCDeviceInfo(device_id="dummy-0", name="Dummy Cam", backend="mock")

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def get_specs(self) -> dict[UVCControlName, UVCControlSpec]:
        return dict(self._specs)

    def get_control(self, control: UVCControlName) -> UVCControlState:
        return self._state[control]

    def set_control(
        self,
        control: UVCControlName,
        value: int,
        *,
        is_auto: bool = False,
        settle_ms: int | None = None,
    ) -> UVCControlState:
        state = UVCControlState(value=value, is_auto=is_auto)
        self._state[control] = state
        self.set_calls.append((control, value, is_auto))
        return state


class _DummyFrames(FrameProvider):
    def __init__(self, decode_settings: DecodeSettings | None = None) -> None:
        super().__init__(decode_settings=decode_settings)
        self.opened = False
        self.closed = False
        self.counter = 0

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def read_frame(self) -> CapturedFrame:
        self.counter += 1
        val = 100 if self.counter % 2 == 1 else 200
        rgb = np.full((4, 4, 3), val, dtype=np.uint8)
        return CapturedFrame(
            rgb=rgb,
            timestamp_s=float(self.counter) * 0.033,
            decode_settings=self.decode_settings,
        )

    def flush_buffer(self, count: int = 4) -> int:
        for _ in range(count):
            self.read_frame()
        return count


def test_uvc_controller_snapshot_reset_and_restore() -> None:
    """UVCController resets auto/digital controls and restores snapshots in safe order."""
    with _DummyUVC() as uvc:
        assert uvc.opened
        initial = uvc.snapshot()
        assert initial.controls[UVCControlName.BRIGHTNESS].value == 150

        uvc.reset_to_clean_manual()
        assert uvc.get_control(UVCControlName.AUTO_EXPOSURE).value == 0
        assert not uvc.get_control(UVCControlName.EXPOSURE).is_auto
        assert uvc.get_control(UVCControlName.BRIGHTNESS).value == 128

        uvc.set_control(UVCControlName.GAIN, 120)
        uvc.set_calls.clear()
        uvc.restore_snapshot(initial)

        # Auto toggle is restored before non-auto sensor/digital values.
        assert uvc.set_calls[0][0] in AUTO_MODE_CONTROLS
        assert uvc.get_control(UVCControlName.BRIGHTNESS).value == 150
        assert uvc.get_control(UVCControlName.GAIN).value == 64

    assert uvc.closed


def test_uvc_controller_apply_settings_rejects_unsupported_control() -> None:
    """apply_settings raises UVCControlError when control is unsupported."""
    with _DummyUVC() as uvc:
        bad = UVCSettings(
            controls={UVCControlName.FOCUS: UVCControlState(value=10, is_auto=False)}
        )
        with pytest.raises(UVCControlError):
            uvc.apply_settings(bad)


def test_uvc_control_groups_do_not_overlap() -> None:
    """Digital neutral controls and auto-mode controls are disjoint."""
    assert set(DIGITAL_NEUTRAL_CONTROLS).isdisjoint(AUTO_MODE_CONTROLS)


def test_frame_provider_averaging_and_shape_validation() -> None:
    """FrameProvider validates frame arrays and averages bursts in float32 [0, 1]."""
    with _DummyFrames() as frames:
        assert frames.opened
        avg = frames.read_averaged_frames(2)
        assert avg.dtype == np.float32
        assert avg.shape == (4, 4, 3)
        np.testing.assert_allclose(avg, 150.0 / 255.0, atol=1e-5)

        with pytest.raises(ValueError):
            frames.read_averaged_frames(0)

    assert frames.closed

    with pytest.raises(ValueError):
        CapturedFrame(
            rgb=np.zeros((4, 4), dtype=np.uint8),
            timestamp_s=0.0,
            decode_settings=DecodeSettings(),
        )

    with pytest.raises(ValueError):
        CapturedFrame(
            rgb=np.zeros((4, 4, 3), dtype=np.float32),
            timestamp_s=0.0,
            decode_settings=DecodeSettings(),
        )
