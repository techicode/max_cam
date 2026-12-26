"""Integration tests for interactive calibrate wizard and deploy-obs CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from max_cam.calibration import ProfileStore, UVCBackupManager, run_interactive_calibration
from max_cam.capture import DEFAULT_SYNTHETIC_SCENES, MockFrameProvider, SyntheticStage
from max_cam.cli import app
from max_cam.color import identity_lut, write_cube
from max_cam.exceptions import OBSIntegrationError
from max_cam.models import (
    ColorRange,
    ColorStyle,
    DecodeSettings,
    ProfileConfig,
    UVCControlName,
    UVCDeviceInfo,
    UVCSettings,
)
from max_cam.obs import OBSDeployReport
from max_cam.uvc import MockUVCController

runner = CliRunner()

_STAGE_MAP = {
    "white_sheet": SyntheticStage.WHITE_SHEET,
    "normal": SyntheticStage.NORMAL,
    "close_up": SyntheticStage.CLOSE_UP,
    "side_shadow": SyntheticStage.SIDE_SHADOW,
}


def test_wizard_runs_end_to_end_and_rolls_back_on_ctrl_c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_interactive_calibration exports verified artifacts and rolls back UVC on Ctrl+C."""
    dev = UVCDeviceInfo(device_id="mock-c920", name="Mock C920", backend="mock")
    monkeypatch.setattr("max_cam.calibration.wizard.resolve_device", lambda _: dev)

    ctrl = MockUVCController(device_info=dev, default_settle_ms=0)
    scene = DEFAULT_SYNTHETIC_SCENES["cool_blue_tint"]
    frames = MockFrameProvider(
        ctrl,
        scene=scene,
        decode_settings=DecodeSettings(width=320, height=180, fps=30),
    )

    def _switch(key: str) -> None:
        if key in _STAGE_MAP:
            frames.stage = _STAGE_MAP[key]

    report = run_interactive_calibration(
        profile_name="dia_wizard",
        device="Mock C920",
        style=ColorStyle.WARM_NATURAL,
        color_range=ColorRange.PARTIAL,
        width=320,
        height=180,
        fps=30,
        countdown_s=0,
        output_dir=tmp_path / "out",
        profiles_dir=tmp_path / "profiles",
        backups_dir=tmp_path / "backups",
        interactive=False,
        notify_fn=lambda _: None,
        sleep_fn=lambda _: None,
        controller_factory=lambda _: ctrl,
        frame_provider_factory=lambda _d, _dec: frames,
        on_capture_stage=_switch,
    )

    assert report.stage2.cube_report.passed
    assert report.stage2.lut_path.is_file()
    assert report.stage2.before_after_path.is_file()
    assert ProfileStore(tmp_path / "profiles").load("dia_wizard").style is ColorStyle.WARM_NATURAL
    assert len(UVCBackupManager(tmp_path / "backups").list_snapshots()) == 1

    # Now simulate Ctrl+C mid-calibration and verify UVC state is restored to initial defaults
    ctrl_abort = MockUVCController(device_info=dev, default_settle_ms=0)
    frames_abort = MockFrameProvider(
        ctrl_abort,
        scene=scene,
        decode_settings=DecodeSettings(width=320, height=180, fps=30),
    )

    def _abort_on_stage(key: str) -> None:
        if key == "white_sheet":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run_interactive_calibration(
            profile_name="aborted",
            device="Mock C920",
            countdown_s=0,
            output_dir=tmp_path / "out2",
            profiles_dir=tmp_path / "profiles2",
            backups_dir=tmp_path / "backups2",
            interactive=False,
            notify_fn=lambda _: None,
            sleep_fn=lambda _: None,
            controller_factory=lambda _: ctrl_abort,
            frame_provider_factory=lambda _d, _dec: frames_abort,
            on_capture_stage=_abort_on_stage,
        )

    assert ctrl_abort._state[UVCControlName.EXPOSURE].is_auto
    assert ctrl_abort._state[UVCControlName.BRIGHTNESS].value == 128
    assert ctrl_abort._state[UVCControlName.FOCUS].value == 0


def test_cli_calibrate_and_deploy_obs_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`max-cam calibrate` and `max-cam deploy-obs` work cleanly through CliRunner."""
    dev = UVCDeviceInfo(device_id="mock-c920", name="Mock C920", backend="mock")
    ctrl = MockUVCController(device_info=dev, default_settle_ms=0)
    frames = MockFrameProvider(
        ctrl,
        scene=DEFAULT_SYNTHETIC_SCENES["cool_blue_tint"],
        decode_settings=DecodeSettings(width=320, height=180, fps=30),
    )

    def _fake_wizard(**kwargs: Any) -> Any:
        kwargs["controller_factory"] = lambda _: ctrl
        kwargs["frame_provider_factory"] = lambda _d, _dec: frames
        kwargs["sleep_fn"] = lambda _: None
        kwargs["on_capture_stage"] = lambda k: setattr(
            frames, "stage", _STAGE_MAP.get(k, SyntheticStage.NORMAL)
        )
        return run_interactive_calibration(**kwargs)

    monkeypatch.setattr("max_cam.calibration.wizard.resolve_device", lambda _: dev)
    monkeypatch.setattr("max_cam.cli.run_interactive_calibration", _fake_wizard)

    profiles_dir = tmp_path / "profiles"
    res_cal = runner.invoke(
        app,
        [
            "calibrate",
            "--profile",
            "dia",
            "--no-prompt",
            "--countdown",
            "0",
            "--width",
            "320",
            "--height",
            "180",
            "--output-dir",
            str(tmp_path / "out"),
            "--profiles-dir",
            str(profiles_dir),
            "--backups-dir",
            str(tmp_path / "backups"),
        ],
    )
    assert res_cal.exit_code == 0, res_cal.stdout
    assert "AutoCamCal-OBS Calibration" in res_cal.stdout
    assert "Artifacts ->" in res_cal.stdout

    # Now test deploy-obs on the saved profile
    class _FakeDeployer:
        def __init__(self, **_: Any) -> None:
            pass

        def deploy_profile(self, profile: ProfileConfig, source_name: str) -> OBSDeployReport:
            assert profile.lut_path is not None
            return OBSDeployReport(
                source_name=source_name,
                lut_path=Path(profile.lut_path),
                lut_action="created",
                sharpen_action="created",
                warnings=("Old filter warning",),
            )

    monkeypatch.setattr("max_cam.cli.OBSFilterDeployer", _FakeDeployer)
    res_obs = runner.invoke(
        app,
        ["deploy-obs", "dia", "--source", "Webcam C920", "--profiles-dir", str(profiles_dir)],
    )
    assert res_obs.exit_code == 0, res_obs.stdout
    assert "clut_filter=created" in res_obs.stdout
    assert "Old filter warning" in res_obs.stdout

    # Unreachable OBS exits with code 1
    lut_file = tmp_path / "manual.cube"
    write_cube(lut_file, identity_lut(5), verify=False)
    ProfileStore(profiles_dir).save(
        ProfileConfig(
            name="manual",
            device_id="c920",
            device_name="C920",
            uvc_settings=UVCSettings(),
            lut_path=str(lut_file),
        )
    )

    class _FailDeployer:
        def __init__(self, **_: Any) -> None:
            pass

        def deploy_profile(self, *_: Any, **__: Any) -> OBSDeployReport:
            raise OBSIntegrationError("OBS closed")

    monkeypatch.setattr("max_cam.cli.OBSFilterDeployer", _FailDeployer)
    res_fail = runner.invoke(
        app,
        ["deploy-obs", "manual", "--source", "Webcam", "--profiles-dir", str(profiles_dir)],
    )
    assert res_fail.exit_code == 1
