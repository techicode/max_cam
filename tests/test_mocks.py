"""Tests for MockUVCController and MockFrameProvider synthetic behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from max_cam.calibration import UVCBackupManager, uvc_rollback_guard
from max_cam.capture import (
    DEFAULT_SYNTHETIC_SCENES,
    MockFrameProvider,
    SyntheticStage,
)
from max_cam.exceptions import CameraBusyError, UVCControlError
from max_cam.models import UVCControlName
from max_cam.uvc import MockUVCController


def test_mock_uvc_dynamic_specs_and_rollback(tmp_path: Path) -> None:
    """MockUVCController discovers dynamic specs, snaps steps, and rolls back on Ctrl+C."""
    ctrl = MockUVCController(default_settle_ms=0)
    backup_mgr = UVCBackupManager(tmp_path / "backups")

    with ctrl:
        specs = ctrl.get_specs()
        assert UVCControlName.FOCUS in specs
        assert specs[UVCControlName.FOCUS].step == 5
        assert ctrl.get_control(UVCControlName.EXPOSURE).is_auto

        with pytest.raises(KeyboardInterrupt), uvc_rollback_guard(ctrl, backup_manager=backup_mgr):
            ctrl.reset_to_clean_manual()
            assert not ctrl.get_control(UVCControlName.AUTO_EXPOSURE).value
            ctrl.set_control(UVCControlName.FOCUS, 47)  # snaps to 45
            assert ctrl.get_control(UVCControlName.FOCUS).value == 45
            ctrl.set_control(UVCControlName.GAIN, 140)
            raise KeyboardInterrupt()

        # Restored back to initial state
        assert ctrl.get_control(UVCControlName.EXPOSURE).is_auto
        assert ctrl.get_control(UVCControlName.GAIN).value == 0
        assert ctrl.get_control(UVCControlName.FOCUS).value == 0

        with pytest.raises(UVCControlError):
            ctrl.set_control(UVCControlName.GAIN, 999)


def test_mock_frame_provider_reacts_to_uvc_controls() -> None:
    """MockFrameProvider reflects Focus sharpness, White Balance tint, Exposure, and Gain."""
    scene = DEFAULT_SYNTHETIC_SCENES["cool_blue_tint"]
    with (
        MockUVCController(default_settle_ms=0) as ctrl,
        MockFrameProvider(ctrl, scene=scene) as frames,
    ):
        ctrl.reset_to_clean_manual()

        # Focus peak: optimal_focus (45) produces higher high-frequency contrast than 150
        ctrl.set_control(UVCControlName.FOCUS, 45)
        sharp_rgb = frames.read_frame().rgb.astype(np.float32)
        ctrl.set_control(UVCControlName.FOCUS, 180)
        blur_rgb = frames.read_frame().rgb.astype(np.float32)
        assert np.std(np.diff(sharp_rgb, axis=1)) > np.std(np.diff(blur_rgb, axis=1))

        # White Balance on white sheet: increasing Kelvin shifts R/B ratio upward
        frames.stage = SyntheticStage.WHITE_SHEET
        ctrl.set_control(UVCControlName.FOCUS, 45)
        ctrl.set_control(UVCControlName.WHITE_BALANCE, 3000)
        cool_sheet = frames.read_averaged_frames(3)
        ctrl.set_control(UVCControlName.WHITE_BALANCE, 6400)
        warm_sheet = frames.read_averaged_frames(3)
        cool_rb = float(np.mean(cool_sheet[..., 0]) / max(1e-5, np.mean(cool_sheet[..., 2])))
        warm_rb = float(np.mean(warm_sheet[..., 0]) / max(1e-5, np.mean(warm_sheet[..., 2])))
        assert warm_rb > cool_rb

        # Exposure & Gain increase brightness
        ctrl.set_control(UVCControlName.EXPOSURE, -8)
        dark = frames.read_frame().rgb
        ctrl.set_control(UVCControlName.EXPOSURE, -4)
        bright = frames.read_frame().rgb
        assert float(np.mean(bright)) > float(np.mean(dark))


def test_mock_frame_provider_busy_raises_camera_busy() -> None:
    """MockFrameProvider raises CameraBusyError when device is simulated as locked."""
    with MockUVCController() as ctrl:
        busy_frames = MockFrameProvider(ctrl, simulate_busy=True)
        with pytest.raises(CameraBusyError):
            busy_frames.open()
