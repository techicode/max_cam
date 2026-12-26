"""Interactive guided calibration wizard orchestrating pre-flight, Stage 1, and Stage 2."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from max_cam.calibration.pipeline import (
    Stage1Result,
    Stage2Result,
    run_stage1_uvc_calibration,
    run_stage2_lut_calibration,
)
from max_cam.calibration.store import ProfileStore, UVCBackupManager, uvc_rollback_guard
from max_cam.capture.base import FrameProvider
from max_cam.capture.mock import MockFrameProvider
from max_cam.capture.pyav import PyAVFrameProvider
from max_cam.color import FourCaptureBundle
from max_cam.models import (
    ColorRange,
    ColorStyle,
    DecodeSettings,
    UVCDeviceInfo,
)
from max_cam.uvc.base import UVCController
from max_cam.uvc.factory import create_uvc_controller, resolve_device
from max_cam.vision import evaluate_white_sheet_roi


@dataclass(frozen=True, slots=True)
class CalibrationWizardReport:
    """Complete output of a guided standalone calibration session."""

    device_info: UVCDeviceInfo
    stage1: Stage1Result
    stage2: Stage2Result


def _countdown_and_capture(
    frames: FrameProvider,
    *,
    label: str,
    frame_count: int,
    countdown_s: int,
    prompt_fn: Callable[[str], None] | None,
    notify_fn: Callable[[str], None],
    sleep_fn: Callable[[float], None],
    on_capture_stage: Callable[[str], None] | None,
    stage_key: str,
) -> np.ndarray:
    notify_fn(f"\n[Etapa 2] Preparando {label}...")
    if on_capture_stage is not None:
        on_capture_stage(stage_key)
    if prompt_fn is not None:
        prompt_fn(f"Presiona Enter cuando estés listo para {label}...")
    for sec in range(max(0, countdown_s), 0, -1):
        notify_fn(f"  Capturando en {sec}...")
        sleep_fn(1.0)
    frames.flush_buffer(2)
    return frames.read_averaged_frames(frame_count)


def run_interactive_calibration(
    *,
    profile_name: str = "default",
    device: str | UVCDeviceInfo | None = None,
    style: ColorStyle = ColorStyle.NEUTRAL,
    color_range: ColorRange = ColorRange.PARTIAL,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    countdown_s: int = 3,
    output_dir: Path = Path("output"),
    profiles_dir: Path = Path("profiles"),
    backups_dir: Path = Path("backups"),
    interactive: bool = True,
    notify_fn: Callable[[str], None] | None = None,
    prompt_fn: Callable[[str], None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    controller_factory: Callable[[UVCDeviceInfo], UVCController] | None = None,
    frame_provider_factory: Callable[[UVCDeviceInfo, DecodeSettings], FrameProvider] | None = None,
    on_capture_stage: Callable[[str], None] | None = None,
) -> CalibrationWizardReport:
    """Run full standalone calibration under automatic UVC backup & rollback protection."""
    notify = notify_fn or print
    sleeper = sleep_fn or time.sleep
    prompter: Callable[[str], None] | None = (
        prompt_fn if prompt_fn is not None else ((lambda msg: input(msg)) if interactive else None)
    )

    device_info = resolve_device(device)
    decode_settings = DecodeSettings(
        width=width,
        height=height,
        fps=fps,
        color_range=color_range,
    )
    ctrl_factory = controller_factory or (lambda dev: create_uvc_controller(dev))
    frame_factory = frame_provider_factory or (
        lambda dev, dec: PyAVFrameProvider(dev, decode_settings=dec)
    )

    backup_mgr = UVCBackupManager(backups_dir)
    profile_store = ProfileStore(profiles_dir)

    notify(
        f"Iniciando calibración standalone en '{device_info.name}' "
        f"({width}x{height}@{fps}, Rec.709 {color_range.value})."
    )

    with (
        ctrl_factory(device_info) as controller,
        frame_factory(device_info, decode_settings) as frames,
        uvc_rollback_guard(controller, backup_manager=backup_mgr),
    ):
        def _stage1_prompt(stage_key: str) -> None:
            if on_capture_stage is not None:
                on_capture_stage(stage_key)
            if stage_key == "focus":
                notify("\n[Etapa 1/3] Calibrando Focus: mira de frente a la cámara...")
            elif stage_key == "white_sheet":
                notify(
                    "\n[Etapa 1/3] Calibrando White Balance: sostén una hoja blanca "
                    "frente al rostro cubriendo el centro del encuadre."
                )
                if prompter is not None:
                    prompter("Presiona Enter con la hoja blanca en posición...")
            elif stage_key == "normal":
                notify(
                    "\n[Etapa 1/3] Calibrando Exposure y Gain: baja la hoja y haz un "
                    "leve movimiento natural de cabeza/mano."
                )
                if prompter is not None:
                    prompter("Presiona Enter en postura normal...")

        hw_flush = 2 if isinstance(frames, MockFrameProvider) else 10
        stage1 = run_stage1_uvc_calibration(
            controller,
            frames,
            on_stage_switch=_stage1_prompt,
            flush_count=hw_flush,
        )

        # Stage 2: 4 guided captures
        cap_a = _countdown_and_capture(
            frames,
            label="Captura A (hoja blanca frente al rostro, 10 frames)",
            frame_count=10,
            countdown_s=countdown_s,
            prompt_fn=prompter,
            notify_fn=notify,
            sleep_fn=sleeper,
            on_capture_stage=on_capture_stage,
            stage_key="white_sheet",
        )
        wb_check = evaluate_white_sheet_roi(cap_a)
        if not wb_check.in_linear_zone:
            notify(
                f"Advertencia en Captura A ({wb_check.status}): "
                f"RGB={tuple(round(v, 1) for v in wb_check.mean_rgb_8bit)}, "
                f"clipping={wb_check.clipped_fraction:.2%}"
            )
            if prompter is not None:
                prompter(
                    "Ajusta la distancia/ángulo de la hoja y presiona Enter para reintentar..."
                )
                cap_a = _countdown_and_capture(
                    frames,
                    label="Captura A (reintento hoja blanca, 10 frames)",
                    frame_count=10,
                    countdown_s=countdown_s,
                    prompt_fn=None,
                    notify_fn=notify,
                    sleep_fn=sleeper,
                    on_capture_stage=on_capture_stage,
                    stage_key="white_sheet",
                )

        cap_b = _countdown_and_capture(
            frames,
            label="Captura B (postura normal mirando a cámara, 10 frames)",
            frame_count=10,
            countdown_s=countdown_s,
            prompt_fn=prompter,
            notify_fn=notify,
            sleep_fn=sleeper,
            on_capture_stage=on_capture_stage,
            stage_key="normal",
        )
        cap_c = _countdown_and_capture(
            frames,
            label="Captura C (acercamiento ~20 cm hacia la cámara, 5 frames)",
            frame_count=5,
            countdown_s=countdown_s,
            prompt_fn=prompter,
            notify_fn=notify,
            sleep_fn=sleeper,
            on_capture_stage=on_capture_stage,
            stage_key="close_up",
        )
        cap_d = _countdown_and_capture(
            frames,
            label="Captura D (giro lateral ~45° o leve alejamiento, 5 frames)",
            frame_count=5,
            countdown_s=countdown_s,
            prompt_fn=prompter,
            notify_fn=notify,
            sleep_fn=sleeper,
            on_capture_stage=on_capture_stage,
            stage_key="side_shadow",
        )

        bundle = FourCaptureBundle(
            white_sheet=cap_a,
            normal=cap_b,
            closeup=cap_c,
            side_shadow=cap_d,
        )
        stage2 = run_stage2_lut_calibration(
            controller,
            bundle,
            profile_name=profile_name,
            output_dir=output_dir,
            profile_store=profile_store,
            style=style,
            decode_settings=decode_settings,
        )

    return CalibrationWizardReport(
        device_info=device_info,
        stage1=stage1,
        stage2=stage2,
    )
