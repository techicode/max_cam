"""CLI and lifecycle tests for `max-cam gui` and `--log` option."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from max_cam.cli import app
from max_cam.gui import GuiSessionConfig

runner = CliRunner()


def test_cli_help_lists_gui_command() -> None:
    """`max-cam --help` and `max-cam gui --help` expose GUI options including --log and --demo."""
    res_root = runner.invoke(app, ["--help"])
    assert res_root.exit_code == 0
    assert "gui" in res_root.stdout

    res_gui = runner.invoke(app, ["gui", "--help"])
    assert res_gui.exit_code == 0
    for opt in ("--demo", "--log", "--log-file", "--profile", "--color-range", "--style"):
        assert opt in res_gui.stdout


def test_cli_gui_passes_config_and_log_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`max-cam gui` forwards profile, demo, and --log/--log-file options to launch_gui."""
    captured: dict[str, Any] = {}
    fake_log = tmp_path / "gui.log"

    def _fake_launch(
        config: GuiSessionConfig,
        *,
        countdown_s: int,
        show_log_panel: bool,
        log_file: Path | None,
        auto_demo_walkthrough: bool,
    ) -> Path | None:
        captured["config"] = config
        captured["countdown_s"] = countdown_s
        captured["show_log_panel"] = show_log_panel
        captured["log_file"] = log_file
        captured["auto_demo_walkthrough"] = auto_demo_walkthrough
        return log_file

    monkeypatch.setattr("max_cam.cli.launch_gui", _fake_launch)

    result = runner.invoke(
        app,
        [
            "gui",
            "--profile",
            "noche",
            "--style",
            "filmic",
            "--color-range",
            "full",
            "--demo",
            "--log",
            "--log-file",
            str(fake_log),
            "--countdown",
            "1",
        ],
    )
    assert result.exit_code == 0, result.stdout
    cfg: GuiSessionConfig = captured["config"]
    assert cfg.profile_name == "noche"
    assert cfg.demo_mode is True
    assert captured["show_log_panel"] is True
    assert captured["log_file"] == fake_log
    assert captured["countdown_s"] == 1
    assert "Log guardado en" in result.stdout


def test_gui_app_reconnect_guard_resize_and_saved_obs_deploy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reconnect guard, resize scaling, and saved-profile OBS deployment in GUI."""
    import tkinter as tk
    from types import SimpleNamespace

    from PIL import Image

    from max_cam.calibration import ProfileStore
    from max_cam.gui.app import MaxCamGuiApp
    from max_cam.gui.session import CalibrationStep, GuiCalibrationSession

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")

    root.withdraw()
    cfg = GuiSessionConfig(
        profile_name="gui_guard",
        demo_mode=True,
        output_dir=tmp_path / "out",
        profiles_dir=tmp_path / "profiles",
        backups_dir=tmp_path / "backups",
    )
    app_ui = MaxCamGuiApp(root, initial_config=cfg, auto_start=False)
    try:
        app_ui.connect_camera(force=True)
        assert app_ui.session is not None
        app_ui.session.step = CalibrationStep.COMPLETE
        app_ui.session.completed = True

        # Create a 1600x450 comparison image to verify resize scaling
        cmp_path = tmp_path / "out" / "cmp.png"
        cmp_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1600, 450), color=(120, 140, 160)).save(cmp_path)
        with Image.open(cmp_path) as im:
            app_ui._cmp_source_image = im.copy()
        app_ui._render_cmp_image((1400, 800))
        assert app_ui._photo_cmp is not None
        assert app_ui._photo_cmp.width() > 1200

        app_ui.notebook.select(1)

        # Cancelled reconnect must keep session and comparison intact
        monkeypatch.setattr("max_cam.gui.app.messagebox.askyesno", lambda *a, **k: False)
        prev_session = app_ui.session
        app_ui.connect_camera()
        assert app_ui.session is prev_session
        assert app_ui._cmp_source_image is not None
        assert app_ui.notebook.index("current") == 1

        # Confirmed reconnect must clear comparison state and return to tab 0
        monkeypatch.setattr("max_cam.gui.app.messagebox.askyesno", lambda *a, **k: True)
        app_ui.connect_camera()
        assert isinstance(app_ui.session, GuiCalibrationSession)
        assert app_ui.session is not prev_session
        assert app_ui._cmp_source_image is None
        assert app_ui.notebook.index("current") == 0

        # Deploying without active artifacts loads saved profile from profiles_dir
        fake_session = GuiCalibrationSession(cfg)
        fake_session.start()
        fake_session.capture_initial_baseline()
        fake_session.run_focus_step()
        fake_session.run_white_balance_step()
        fake_session.run_exposure_gain_step()
        for k in ("A", "B", "C", "D"):
            fake_session.capture_stage2_shot(k)
        artifacts = fake_session.finalize_and_capture_result()
        fake_session.cancel_and_restore()
        assert ProfileStore(cfg.profiles_dir).load("gui_guard").lut_path == str(
            artifacts.stage2.lut_path
        )

        deployed: list[tuple[str, str, str | None]] = []

        class _FakeDeployer:
            def __init__(self, *, host: str, port: int, password: str | None = None) -> None:
                deployed.append((host, str(port), password))

            def deploy_profile(self, profile: Any, *, source_name: str) -> Any:
                return SimpleNamespace(
                    source_name=source_name,
                    lut_action="created",
                    sharpen_action="updated",
                    lut_path=profile.lut_path,
                    warnings=(),
                )

        monkeypatch.setattr("max_cam.gui.app.OBSFilterDeployer", _FakeDeployer)
        app_ui.var_obs_pass.set("secret")
        app_ui._deploy_profile_worker()
        assert deployed == [("localhost", "4455", "secret")]
    finally:
        app_ui.on_close()

