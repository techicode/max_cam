"""CLI tests for AutoCamCal-OBS root entrypoint."""

from __future__ import annotations

from typer.testing import CliRunner

from max_cam import __version__
from max_cam.cli import app

runner = CliRunner()


def test_cli_version_and_help() -> None:
    """CLI reports version and lists all 7 commands in --help."""
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert __version__ in res_ver.stdout

    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    for cmd in (
        "calibrate",
        "preview",
        "apply-uvc",
        "deploy-obs",
        "restore-backup",
        "list-devices",
        "simulate",
    ):
        assert cmd in res_help.stdout
