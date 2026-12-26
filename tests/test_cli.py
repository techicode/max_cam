"""CLI tests for AutoCamCal-OBS base entrypoint."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from max_cam import __version__
from max_cam.cli import app

runner = CliRunner()


def test_cli_version_and_help() -> None:
    """CLI reports version and lists all planned subcommands in --help."""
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


@pytest.mark.parametrize(
    "args",
    [
        ["list-devices"],
        ["restore-backup"],
        ["simulate"],
        ["calibrate"],
        ["preview", "dia"],
        ["apply-uvc", "dia"],
        ["deploy-obs", "dia", "--source", "Webcam"],
    ],
)
def test_cli_registered_commands_fail_explicitly_until_implemented(args: list[str]) -> None:
    """Stub commands report planned track clearly and exit non-zero."""
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "Track" in result.stdout
