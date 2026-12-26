"""CLI entrypoint for AutoCamCal-OBS (`max-cam`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from max_cam import __version__
from max_cam.calibration import ProfileStore, UVCBackupManager, run_simulation
from max_cam.capture import PyAVFrameProvider, run_live_preview
from max_cam.color import identity_lut, read_cube
from max_cam.exceptions import MaxCamError
from max_cam.models import ColorRange, ColorStyle
from max_cam.uvc import create_uvc_controller, discover_uvc_devices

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
    profiles_dir: Annotated[
        Path,
        typer.Option("--profiles-dir", help="Directory containing saved JSON profiles."),
    ] = Path("profiles"),
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Optional camera name/ID override."),
    ] = None,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", help="Optional frame cap before exiting preview."),
    ] = None,
    apply_uvc_first: Annotated[
        bool,
        typer.Option("--apply-uvc/--no-apply-uvc", help="Apply saved UVC settings before preview."),
    ] = True,
) -> None:
    """Open live side-by-side preview comparing raw signal vs. LUT + Sharpen."""
    try:
        cfg = ProfileStore(profiles_dir).load(profile)
        lut = read_cube(cfg.lut_path) if cfg.lut_path else identity_lut()
        target_device = device or cfg.device_name

        if apply_uvc_first and cfg.uvc_settings.controls:
            with create_uvc_controller(
                target_device,
                default_settle_ms=cfg.uvc_settings.settle_ms,
            ) as ctrl:
                ctrl.apply_settings(cfg.uvc_settings)

        with PyAVFrameProvider(target_device, cfg.decode_settings) as frames:
            count = run_live_preview(
                frames,
                lut,
                cfg.obs_filter_settings,
                max_frames=max_frames,
            )
        console.print(f"[green]Preview closed after {count} frame(s).[/green]")
    except MaxCamError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command("apply-uvc")
def apply_uvc(
    profile: Annotated[
        str,
        typer.Argument(help="Saved profile name whose UVC settings to apply."),
    ],
    profiles_dir: Annotated[
        Path,
        typer.Option("--profiles-dir", help="Directory containing saved JSON profiles."),
    ] = Path("profiles"),
    backups_dir: Annotated[
        Path,
        typer.Option("--backups-dir", help="Directory for pre-apply UVC backup snapshots."),
    ] = Path("backups"),
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Optional camera name/ID override."),
    ] = None,
) -> None:
    """Re-apply saved hardware UVC settings from a profile."""
    try:
        cfg = ProfileStore(profiles_dir).load(profile)
        target_device = device or cfg.device_name
        backup_mgr = UVCBackupManager(backups_dir)

        with create_uvc_controller(
            target_device,
            default_settle_ms=cfg.uvc_settings.settle_ms,
        ) as ctrl:
            backup_mgr.save_snapshot(ctrl.snapshot())
            ctrl.apply_settings(cfg.uvc_settings)
        console.print(
            f"[green]Applied UVC settings from profile '{cfg.name}' to '{target_device}'.[/green]"
        )
    except MaxCamError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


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
    backups_dir: Annotated[
        Path,
        typer.Option("--backups-dir", help="Directory containing saved UVC snapshots."),
    ] = Path("backups"),
) -> None:
    """Restore the most recent saved UVC hardware snapshot."""
    try:
        snap = UVCBackupManager(backups_dir).load_latest(device_id=device)
        with create_uvc_controller(snap.device_name, default_settle_ms=100) as ctrl:
            ctrl.restore_snapshot(snap)
        console.print(
            f"[green]Restored UVC snapshot ({snap.captured_at.isoformat()}) "
            f"to '{snap.device_name}'.[/green]"
        )
    except MaxCamError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command("list-devices")
def list_devices() -> None:
    """List available video devices and their dynamically discovered UVC control ranges."""
    devices = discover_uvc_devices()
    if not devices:
        console.print("[yellow]No video capture devices detected.[/yellow]")
        raise typer.Exit(code=1)

    for dev in devices:
        table = Table(title=f"{dev.name} ({dev.backend})")
        table.add_column("Control", style="cyan")
        table.add_column("Min", justify="right")
        table.add_column("Max", justify="right")
        table.add_column("Step", justify="right")
        table.add_column("Default", justify="right")
        table.add_column("Current", justify="right", style="green")
        table.add_column("Auto", justify="center")

        try:
            with create_uvc_controller(dev, default_settle_ms=0) as ctrl:
                specs = ctrl.get_specs()
                if not specs:
                    console.print(
                        f"[dim]{dev.name} ({dev.backend}): no UVC controls exposed.[/dim]"
                    )
                    continue
                for name, spec in specs.items():
                    state = ctrl.get_control(name)
                    if state.is_auto:
                        auto_txt = "auto"
                    elif spec.supports_auto:
                        auto_txt = "manual"
                    else:
                        auto_txt = "-"
                    table.add_row(
                        name.value,
                        str(spec.min_value),
                        str(spec.max_value),
                        str(spec.step),
                        str(spec.default),
                        str(state.value),
                        auto_txt,
                    )
            console.print(table)
        except MaxCamError as exc:
            console.print(f"[yellow]{dev.name} ({dev.backend}): {exc}[/yellow]")


@app.command()
def simulate(
    scene: Annotated[
        str,
        typer.Option(
            "--scene",
            help=(
                "Synthetic degraded scenario (cool_blue_tint, washed_grey_veil, "
                "low_exposure_noise)."
            ),
        ),
    ] = "cool_blue_tint",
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
    try:
        report = run_simulation(
            scene_name=scene,
            profile_name=f"sim_{scene}",
            style=style,
            color_range=color_range,
            output_dir=output_dir,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    s1 = report.stage1
    opt = report.stage2.optimization

    table = Table(title=f"AutoCamCal-OBS Simulation ({report.scene_name} | {style.value})")
    table.add_column("Metric", style="cyan")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right", style="green")

    table.add_row(
        "White-sheet Oklab Chroma dE",
        f"{opt.before_white_delta_e:.4f}",
        f"{opt.after_white_delta_e:.4f}",
    )
    table.add_row(
        "Skin Luma (Rec.709)",
        f"{opt.before_skin_luma:.3f}",
        f"{opt.after_skin_luma:.3f}",
    )
    table.add_row(
        "Skin YCbCr Angle Error (deg)",
        f"{opt.before_skin_angle_err:.2f}",
        f"{opt.after_skin_angle_err:.2f}",
    )
    table.add_row(
        "Close-up Clipped Fraction",
        f"{opt.before_closeup_clipped:.4f}",
        f"{opt.after_closeup_clipped:.4f}",
    )
    table.add_row(
        "Black Floor (P02 Luma)",
        f"{opt.before_black_p02:.3f}",
        f"{opt.after_black_p02:.3f}",
    )
    console.print(table)
    console.print(
        f"UVC -> Focus={s1.focus_value}, WB={s1.white_balance_kelvin}K, "
        f"Exposure={s1.exposure_value}, Gain={s1.gain_value}"
    )
    console.print(
        f"Artifacts -> LUT={report.stage2.lut_path} | "
        f"Preview={report.stage2.before_after_path} | "
        f"Profile={report.stage2.profile_path}"
    )
