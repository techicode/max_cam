"""Tests for list-devices, apply-uvc, restore-backup, and live preview CLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from max_cam.calibration import ProfileStore, UVCBackupManager
from max_cam.capture import MockFrameProvider, run_live_preview
from max_cam.cli import app
from max_cam.color import identity_lut, write_cube
from max_cam.exceptions import CameraBusyError
from max_cam.models import (
    OBSFilterSettings,
    ProfileConfig,
    UVCControlName,
    UVCControlState,
    UVCDeviceInfo,
    UVCSettings,
)
from max_cam.uvc import MockUVCController

runner = CliRunner()


def test_run_live_preview_renders_and_exits_on_q_key() -> None:
    """run_live_preview renders side-by-side BGR frames and exits on 'q' keypress."""
    displayed: list[tuple[str, tuple[int, ...]]] = []

    def _fake_display(win: str, bgr: np.ndarray) -> int:
        displayed.append((win, bgr.shape))
        return ord("q") if len(displayed) >= 2 else 0

    with (
        MockUVCController() as ctrl,
        MockFrameProvider(ctrl) as frames,
    ):
        count = run_live_preview(
            frames,
            identity_lut(5),
            OBSFilterSettings(lut_amount=1.0, sharpen=0.10),
            display_fn=_fake_display,
        )

    assert count == 2
    # Side-by-side width = 320*2 + 4 divider, height = 180 + 28 header
    assert displayed[0][1] == (180 + 28, 320 * 2 + 4, 3)


def test_cli_list_devices_displays_dynamic_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    """`max-cam list-devices` discovers devices and prints dynamic UVC ranges."""
    ctrl = MockUVCController(
        device_info=UVCDeviceInfo(device_id="c920-0", name="HD Pro Webcam C920", backend="dshow")
    )
    monkeypatch.setattr("max_cam.cli.discover_uvc_devices", lambda: [ctrl.device_info])
    monkeypatch.setattr("max_cam.cli.create_uvc_controller", lambda *_a, **_kw: ctrl)

    result = runner.invoke(app, ["list-devices"])
    assert result.exit_code == 0, result.stdout
    assert "HD Pro Webcam C920" in result.stdout
    assert "white_balance" in result.stdout
    assert "exposure" in result.stdout


def test_cli_apply_uvc_and_restore_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`apply-uvc` saves a pre-apply backup and applies profile; `restore-backup` reverts."""
    profiles_dir = tmp_path / "profiles"
    backups_dir = tmp_path / "backups"
    ctrl = MockUVCController(default_settle_ms=0)

    profile = ProfileConfig(
        name="dia",
        device_id=ctrl.device_info.device_id,
        device_name=ctrl.device_info.name,
        uvc_settings=UVCSettings(
            settle_ms=0,
            controls={
                UVCControlName.AUTO_EXPOSURE: UVCControlState(value=0, is_auto=False),
                UVCControlName.EXPOSURE: UVCControlState(value=-6, is_auto=False),
                UVCControlName.GAIN: UVCControlState(value=30, is_auto=False),
            },
        ),
    )
    ProfileStore(profiles_dir).save(profile)
    monkeypatch.setattr("max_cam.cli.create_uvc_controller", lambda *_a, **_kw: ctrl)

    res_apply = runner.invoke(
        app,
        [
            "apply-uvc",
            "dia",
            "--profiles-dir",
            str(profiles_dir),
            "--backups-dir",
            str(backups_dir),
        ],
    )
    assert res_apply.exit_code == 0, res_apply.stdout
    assert ctrl._state[UVCControlName.EXPOSURE].value == -6
    assert ctrl._state[UVCControlName.GAIN].value == 30
    assert len(UVCBackupManager(backups_dir).list_snapshots()) == 1

    res_restore = runner.invoke(
        app,
        ["restore-backup", "--backups-dir", str(backups_dir)],
    )
    assert res_restore.exit_code == 0, res_restore.stdout
    # Restored back to initial default GAIN=0 and EXPOSURE=-5
    assert ctrl._state[UVCControlName.GAIN].value == 0
    assert ctrl._state[UVCControlName.EXPOSURE].value == -5


def test_cli_preview_runs_and_handles_busy_camera(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`max-cam preview` streams LUT+Sharpen frames and reports CameraBusyError cleanly."""
    profiles_dir = tmp_path / "profiles"
    lut_path = tmp_path / "dia_20261226_190000.cube"
    write_cube(lut_path, identity_lut(5), verify=False)

    ctrl = MockUVCController(default_settle_ms=0)
    ProfileStore(profiles_dir).save(
        ProfileConfig(
            name="dia",
            device_id=ctrl.device_info.device_id,
            device_name=ctrl.device_info.name,
            uvc_settings=UVCSettings(
                settle_ms=0,
                controls={UVCControlName.GAIN: UVCControlState(value=10, is_auto=False)},
            ),
            lut_path=str(lut_path),
        )
    )

    monkeypatch.setattr("max_cam.cli.create_uvc_controller", lambda *_a, **_kw: ctrl)
    monkeypatch.setattr(
        "max_cam.cli.PyAVFrameProvider",
        lambda *_a, **_kw: MockFrameProvider(ctrl),
    )
    monkeypatch.setattr(
        "max_cam.cli.run_live_preview",
        lambda frames, _lut, _obs, max_frames=None: frames.flush_buffer(max_frames or 2),
    )

    res_ok = runner.invoke(
        app,
        ["preview", "dia", "--profiles-dir", str(profiles_dir), "--max-frames", "3"],
    )
    assert res_ok.exit_code == 0, res_ok.stdout
    assert "3 frame(s)" in res_ok.stdout

    def _busy_provider(*_a: Any, **_kw: Any) -> Any:
        raise CameraBusyError("Camera locked by OBS")

    monkeypatch.setattr("max_cam.cli.PyAVFrameProvider", _busy_provider)
    res_busy = runner.invoke(
        app,
        ["preview", "dia", "--profiles-dir", str(profiles_dir), "--no-apply-uvc"],
    )
    assert res_busy.exit_code == 1
    assert "OBS" in res_busy.stdout
