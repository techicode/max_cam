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
