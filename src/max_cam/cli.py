"""CLI entrypoint for AutoCamCal-OBS (`max-cam`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from max_cam import __version__
from max_cam.calibration import (
    ProfileStore,
    UVCBackupManager,
    run_interactive_calibration,
    run_simulation,
)
from max_cam.capture import PyAVFrameProvider, run_live_preview
from max_cam.color import identity_lut, read_cube
from max_cam.exceptions import MaxCamError
from max_cam.gui import GuiSessionConfig, launch_gui
from max_cam.logging_utils import configure_logging, shutdown_logging
from max_cam.models import ColorRange, ColorStyle
from max_cam.obs import OBSFilterDeployer
from max_cam.uvc import create_uvc_controller, discover_uvc_devices

app = typer.Typer(
    name="max-cam",
    help="AutoCamCal-OBS: standalone UVC webcam calibrator and OBS 3D LUT generator.",
    no_args_is_help=True,
)
console = Console()


def _print_calibration_summary(
    title: str,
    *,
    before_wb: float,
    after_wb: float,
    before_luma: float,
    after_luma: float,
    before_angle: float,
    after_angle: float,
    before_clip: float,
    after_clip: float,
    before_black: float,
    after_black: float,
) -> None:
    table = Table(title=title)
    table.add_column("Metric", style="cyan")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right", style="green")

    table.add_row("White-sheet Oklab Chroma dE", f"{before_wb:.4f}", f"{after_wb:.4f}")
    table.add_row("Skin Luma (Rec.709)", f"{before_luma:.3f}", f"{after_luma:.3f}")
    table.add_row("Skin YCbCr Angle Error (deg)", f"{before_angle:.2f}", f"{after_angle:.2f}")
    table.add_row("Close-up Clipped Fraction", f"{before_clip:.4f}", f"{after_clip:.4f}")
    table.add_row("Black Floor (P02 Luma)", f"{before_black:.3f}", f"{after_black:.3f}")
    console.print(table)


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
        typer.Option("--profile", "-p", help="Profile name (e.g. dia, noche)."),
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
    width: Annotated[int, typer.Option("--width", help="Capture width.")] = 1920,
    height: Annotated[int, typer.Option("--height", help="Capture height.")] = 1080,
    fps: Annotated[int, typer.Option("--fps", help="Capture FPS.")] = 30,
    countdown: Annotated[
        int,
        typer.Option("--countdown", help="Countdown seconds before each Stage 2 capture."),
    ] = 3,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for .cube LUT and before_after.png."),
    ] = Path("output"),
    profiles_dir: Annotated[
        Path,
        typer.Option("--profiles-dir", help="Directory for saved JSON profiles."),
    ] = Path("profiles"),
    backups_dir: Annotated[
        Path,
        typer.Option("--backups-dir", help="Directory for UVC rollback backups."),
    ] = Path("backups"),
    interactive: Annotated[
        bool,
        typer.Option("--interactive/--no-prompt", help="Wait for Enter prompts between steps."),
    ] = True,
    log: Annotated[
        bool,
        typer.Option("--log", help="Enable live console and file (logs/) diagnostic logging."),
    ] = False,
    log_file: Annotated[
        Path | None,
        typer.Option("--log-file", help="Explicit file path for live diagnostic logs."),
    ] = None,
) -> None:
    """Run full Stage 1 (UVC) + Stage 2 (4-capture LUT) calibration wizard."""
    if log or log_file is not None:
        configure_logging(enabled=True, log_file=log_file)
    try:
        report = run_interactive_calibration(
            profile_name=profile,
            device=device,
            style=style,
            color_range=color_range,
            width=width,
            height=height,
            fps=fps,
            countdown_s=countdown,
            output_dir=output_dir,
            profiles_dir=profiles_dir,
            backups_dir=backups_dir,
            interactive=interactive,
            notify_fn=console.print,
        )
    except MaxCamError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt as exc:
        console.print("[yellow]Calibración cancelada. Estado UVC inicial restaurado.[/yellow]")
        raise typer.Exit(code=130) from exc
    finally:
        if log or log_file is not None:
            shutdown_logging()

    s1 = report.stage1
    opt = report.stage2.optimization
    _print_calibration_summary(
        f"AutoCamCal-OBS Calibration ({profile} | {style.value})",
        before_wb=opt.before_white_delta_e,
        after_wb=opt.after_white_delta_e,
        before_luma=opt.before_skin_luma,
        after_luma=opt.after_skin_luma,
        before_angle=opt.before_skin_angle_err,
        after_angle=opt.after_skin_angle_err,
        before_clip=opt.before_closeup_clipped,
        after_clip=opt.after_closeup_clipped,
        before_black=opt.before_black_p02,
        after_black=opt.after_black_p02,
    )
    console.print(
        f"UVC -> Focus={s1.focus_value}, WB={s1.white_balance_kelvin}K, "
        f"Exposure={s1.exposure_value}, Gain={s1.gain_value}"
    )
    console.print(
        f"Artifacts -> LUT={report.stage2.lut_path} | "
        f"Preview={report.stage2.before_after_path} | "
        f"Profile={report.stage2.profile_path}"
    )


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
    password: Annotated[
        str | None,
        typer.Option("--password", help="obs-websocket password (or OBS_WEBSOCKET_PASSWORD env)."),
    ] = None,
    profiles_dir: Annotated[
        Path,
        typer.Option("--profiles-dir", help="Directory containing saved JSON profiles."),
    ] = Path("profiles"),
) -> None:
    """Optionally deploy clut_filter and sharpness_filter to OBS via obs-websocket v5."""
    try:
        cfg = ProfileStore(profiles_dir).load(profile)
        deployer = OBSFilterDeployer(host=host, port=port, password=password)
        report = deployer.deploy_profile(cfg, source_name=source)
    except MaxCamError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    for warning in report.warnings:
        console.print(f"[yellow]Warning: {warning}[/yellow]")
    console.print(
        f"[green]OBS filters deployed on '{report.source_name}': "
        f"clut_filter={report.lut_action} ({report.lut_path}), "
        f"sharpness_filter={report.sharpen_action}.[/green]"
    )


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
def gui(
    profile: Annotated[
        str,
        typer.Option("--profile", "-p", help="Profile name (e.g. dia, noche)."),
    ] = "dia",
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
    demo: Annotated[
        bool,
        typer.Option("--demo", help="Run GUI with synthetic camera/UVC providers (no hardware)."),
    ] = False,
    demo_scene: Annotated[
        str,
        typer.Option("--demo-scene", help="Synthetic scene preset when --demo is enabled."),
    ] = "cool_blue_tint",
    log: Annotated[
        bool,
        typer.Option("--log", help="Enable live console, file (logs/), and in-GUI logging."),
    ] = False,
    log_file: Annotated[
        Path | None,
        typer.Option("--log-file", help="Explicit file path for live diagnostic logs."),
    ] = None,
    countdown: Annotated[
        int,
        typer.Option("--countdown", help="Countdown seconds before Stage 2 captures."),
    ] = 3,
    auto_walkthrough: Annotated[
        bool,
        typer.Option(
            "--auto-walkthrough",
            hidden=True,
            help="Automatically execute all demo steps and close (for smoke verification).",
        ),
    ] = False,
) -> None:
    """Launch the didactic guided calibration GUI with live framing and Initial-vs-Final capture."""
    cfg = GuiSessionConfig(
        profile_name=profile,
        device=device,
        style=style,
        color_range=color_range,
        demo_mode=demo,
        demo_scene=demo_scene,
    )
    active_log = launch_gui(
        cfg,
        countdown_s=countdown,
        show_log_panel=log or (log_file is not None),
        log_file=log_file,
        auto_demo_walkthrough=auto_walkthrough and demo,
    )
    if active_log is not None:
        console.print(f"[cyan]Log guardado en: {active_log}[/cyan]")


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
    _print_calibration_summary(
        f"AutoCamCal-OBS Simulation ({report.scene_name} | {style.value})",
        before_wb=opt.before_white_delta_e,
        after_wb=opt.after_white_delta_e,
        before_luma=opt.before_skin_luma,
        after_luma=opt.after_skin_luma,
        before_angle=opt.before_skin_angle_err,
        after_angle=opt.after_skin_angle_err,
        before_clip=opt.before_closeup_clipped,
        after_clip=opt.after_closeup_clipped,
        before_black=opt.before_black_p02,
        after_black=opt.after_black_p02,
    )
    console.print(
        f"UVC -> Focus={s1.focus_value}, WB={s1.white_balance_kelvin}K, "
        f"Exposure={s1.exposure_value}, Gain={s1.gain_value}"
    )
    console.print(
        f"Artifacts -> LUT={report.stage2.lut_path} | "
        f"Preview={report.stage2.before_after_path} | "
        f"Profile={report.stage2.profile_path}"
    )
