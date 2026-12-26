"""CLI entrypoint for AutoCamCal-OBS (`max-cam`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from max_cam import __version__
from max_cam.models import ColorRange, ColorStyle

app = typer.Typer(
    name="max-cam",
    help="AutoCamCal-OBS: standalone UVC webcam calibrator and OBS 3D LUT generator.",
    no_args_is_help=True,
)
console = Console()


def _not_implemented_yet(command_name: str, planned_track: str) -> None:
    console.print(
        f"[yellow]'{command_name}' is registered in the base CLI and will be implemented in "
        f"{planned_track}.[/yellow]"
    )
    raise typer.Exit(code=2)


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the package version and exit.",
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Root CLI callback."""
    if version:
        typer.echo(f"max-cam {__version__}")
        raise typer.Exit()


@app.command()
def calibrate(
    profile: Annotated[
        str,
        typer.Option("--profile", "-p", help="Profile name (e.g. dia)."),
    ] = "default",
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Camera name or ID."),
    ] = None,
    style: Annotated[
        ColorStyle,
        typer.Option("--style", help="Subtle color preset on top of neutral calibration."),
    ] = ColorStyle.NEUTRAL,
    color_range: Annotated[
        ColorRange,
        typer.Option("--color-range", help="Target OBS color range (partial or full)."),
    ] = ColorRange.PARTIAL,
) -> None:
    """Run full Stage 1 (UVC) + Stage 2 (4-capture LUT) calibration wizard."""
    _ = (profile, device, style, color_range)
    _not_implemented_yet("calibrate", "Track 5 (calibration-cli-obs)")


@app.command()
def preview(
    profile: Annotated[str, typer.Argument(help="Saved profile name to preview live.")],
) -> None:
    """Open live side-by-side preview comparing raw signal vs. LUT + Sharpen."""
    _ = profile
    _not_implemented_yet("preview", "Track 4 (hardware-uvc-capture)")


@app.command("apply-uvc")
def apply_uvc(
    profile: Annotated[
        str,
        typer.Argument(help="Saved profile name whose UVC settings to apply."),
    ],
) -> None:
    """Re-apply saved hardware UVC settings from a profile."""
    _ = profile
    _not_implemented_yet("apply-uvc", "Track 4 (hardware-uvc-capture)")


@app.command("deploy-obs")
def deploy_obs(
    profile: Annotated[str, typer.Argument(help="Saved profile name to inject into OBS.")],
    source: Annotated[
        str,
        typer.Option("--source", "-s", help="OBS video capture source name."),
    ],
    host: Annotated[str, typer.Option("--host", help="obs-websocket host.")] = "localhost",
    port: Annotated[int, typer.Option("--port", help="obs-websocket port.")] = 4455,
) -> None:
    """Optionally deploy clut_filter and sharpness_filter to OBS via obs-websocket v5."""
    _ = (profile, source, host, port)
    _not_implemented_yet("deploy-obs", "Track 5 (calibration-cli-obs)")


@app.command("restore-backup")
def restore_backup(
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Optional camera ID filter."),
    ] = None,
) -> None:
    """Restore the most recent saved UVC hardware snapshot."""
    _ = device
    _not_implemented_yet("restore-backup", "Track 4 (hardware-uvc-capture)")


@app.command("list-devices")
def list_devices() -> None:
    """List available video devices and their dynamically discovered UVC control ranges."""
    _not_implemented_yet("list-devices", "Track 4 (hardware-uvc-capture)")


@app.command()
def simulate(
    style: Annotated[
        ColorStyle,
        typer.Option("--style", help="Color preset to evaluate in synthetic simulation."),
    ] = ColorStyle.NEUTRAL,
    color_range: Annotated[
        ColorRange,
        typer.Option("--color-range", help="Simulated Rec.709 color range."),
    ] = ColorRange.PARTIAL,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory for simulated LUT and before/after comparison.",
        ),
    ] = Path("output/simulate"),
) -> None:
    """Run end-to-end calibration pipeline with synthetic providers (no hardware)."""
    _ = (style, color_range, output_dir)
    _not_implemented_yet("simulate", "Track 3 (lut-optimizer-sim)")
