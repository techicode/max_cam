"""CLI entrypoint for AutoCamCal-OBS (`max-cam`)."""

from __future__ import annotations

import typer

from max_cam import __version__

app = typer.Typer(
    name="max-cam",
    help="AutoCamCal-OBS: standalone UVC webcam calibrator and OBS 3D LUT generator.",
    no_args_is_help=True,
)


@app.callback(invoke_without_command=True)
def main(
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the package version and exit.",
        is_eager=True,
    ),
) -> None:
    """Root CLI callback."""
    if version:
        typer.echo(f"max-cam {__version__}")
        raise typer.Exit()
