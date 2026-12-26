"""Tests for atomic profile persistence, UVC backup manager, and rollback guard."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from max_cam.calibration import ProfileStore, UVCBackupManager, uvc_rollback_guard
from max_cam.exceptions import ProfileError
from max_cam.models import (
    ProfileConfig,
    UVCControlName,
    UVCControlSpec,
    UVCControlState,
    UVCDeviceInfo,
    UVCSettings,
    UVCSnapshot,
)
from max_cam.uvc import UVCController


class _FakeController(UVCController):
    def __init__(self) -> None:
        super().__init__(default_settle_ms=0)
        self._specs = {
            UVCControlName.EXPOSURE: UVCControlSpec(
                name=UVCControlName.EXPOSURE,
                min_value=-11,
                max_value=-2,
                default=-5,
                supports_auto=True,
            ),
            UVCControlName.GAIN: UVCControlSpec(
                name=UVCControlName.GAIN,
                min_value=0,
                max_value=255,
                default=0,
            ),
        }
        self._state = {
            UVCControlName.EXPOSURE: UVCControlState(value=-4, is_auto=True),
            UVCControlName.GAIN: UVCControlState(value=25, is_auto=False),
        }

    @property
    def device_info(self) -> UVCDeviceInfo:
        return UVCDeviceInfo(device_id="usb-cam-1", name="C920", backend="mock")

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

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
        return state


def test_profile_store_save_load_list_and_delete(tmp_path: Path) -> None:
    """ProfileStore saves profiles atomically, lists them, and prevents bad names."""
    store = ProfileStore(tmp_path / "profiles")
    assert store.list_profiles() == []

    profile = ProfileConfig(
        name="noche",
        device_id="usb-cam-1",
        device_name="HD Pro Webcam C920",
        uvc_settings=UVCSettings(
            controls={UVCControlName.GAIN: UVCControlState(value=40, is_auto=False)}
        ),
    )
    saved_path = store.save(profile)
    assert saved_path.is_file()
    assert store.exists("noche")
    assert store.list_profiles() == ["noche"]

    loaded = store.load("noche")
    assert loaded.name == "noche"
    assert loaded.uvc_settings.controls[UVCControlName.GAIN].value == 40

    # No leftover temporary files
    assert [p.name for p in store.base_dir.iterdir()] == ["noche.json"]

    store.delete("noche")
    assert not store.exists("noche")

    with pytest.raises(ProfileError):
        store.load("missing")

    with pytest.raises(ProfileError):
        store.path_for("../escape")


def test_uvc_backup_manager_latest_and_device_filter(tmp_path: Path) -> None:
    """UVCBackupManager resolves latest snapshot globally and per device_id."""
    manager = UVCBackupManager(tmp_path / "backups")
    t0 = datetime(2026, 12, 26, 18, 0, 0, tzinfo=UTC)

    snap1 = UVCSnapshot(
        device_id="cam-A",
        device_name="Cam A",
        backend="mock",
        captured_at=t0,
        controls={UVCControlName.GAIN: UVCControlState(value=10)},
    )
    snap2 = UVCSnapshot(
        device_id="cam-B",
        device_name="Cam B",
        backend="mock",
        captured_at=t0 + timedelta(seconds=5),
        controls={UVCControlName.GAIN: UVCControlState(value=99)},
    )

    manager.save_snapshot(snap1)
    manager.save_snapshot(snap2)

    assert len(manager.list_snapshots()) == 2
    assert manager.load_latest().device_id == "cam-B"
    assert manager.load_latest(device_id="cam-A").controls[UVCControlName.GAIN].value == 10

    with pytest.raises(ProfileError):
        manager.load_latest(device_id="cam-missing")


def test_uvc_rollback_guard_restores_on_exception_and_keyboard_interrupt(tmp_path: Path) -> None:
    """uvc_rollback_guard restores initial hardware state on RuntimeError or Ctrl+C."""
    ctrl = _FakeController()
    manager = UVCBackupManager(tmp_path / "backups")

    # Normal exit preserves new settings and persists initial snapshot
    with uvc_rollback_guard(ctrl, backup_manager=manager):
        ctrl.set_control(UVCControlName.GAIN, 80)
    assert ctrl.get_control(UVCControlName.GAIN).value == 80
    assert manager.load_latest().controls[UVCControlName.GAIN].value == 25

    # RuntimeError triggers rollback
    with pytest.raises(RuntimeError), uvc_rollback_guard(ctrl):
        ctrl.set_control(UVCControlName.GAIN, 200)
        raise RuntimeError("calibration boom")
    assert ctrl.get_control(UVCControlName.GAIN).value == 80

    # KeyboardInterrupt (Ctrl+C) triggers rollback
    with pytest.raises(KeyboardInterrupt), uvc_rollback_guard(ctrl):
        ctrl.set_control(UVCControlName.EXPOSURE, -10, is_auto=False)
        ctrl.set_control(UVCControlName.GAIN, 250)
        raise KeyboardInterrupt()
    assert ctrl.get_control(UVCControlName.GAIN).value == 80
    assert ctrl.get_control(UVCControlName.EXPOSURE).value == -4
