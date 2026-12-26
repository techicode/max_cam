"""Headless-testable session state machine for the didactic guided GUI."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from PIL import Image

from max_cam.calibration.pipeline import (
    Stage1Result,
    Stage2Result,
    calibrate_exposure_gain_step,
    calibrate_focus_step,
    calibrate_white_balance_step,
    run_stage2_lut_calibration,
)
from max_cam.calibration.store import ProfileStore, UVCBackupManager
from max_cam.capture.base import FrameProvider
from max_cam.capture.mock import DEFAULT_SYNTHETIC_SCENES, MockFrameProvider, SyntheticStage
from max_cam.capture.pyav import PyAVFrameProvider
from max_cam.color import (
    FourCaptureBundle,
    apply_obs_pipeline,
    save_before_after_png,
)
from max_cam.exceptions import CalibrationError, UVCControlError
from max_cam.gui.overlays import (
    FramingStatus,
    OverlayMode,
    analyze_framing,
    render_didactic_overlay,
)
from max_cam.models import (
    ColorRange,
    ColorStyle,
    DecodeSettings,
    UVCDeviceInfo,
    UVCSettings,
    UVCSnapshot,
)
from max_cam.uvc.base import UVCController
from max_cam.uvc.factory import create_uvc_controller, resolve_device
from max_cam.uvc.mock import MockUVCController
from max_cam.vision import WhiteSheetReport, evaluate_white_sheet_roi

logger = logging.getLogger("max_cam.gui.session")


class CalibrationStep(StrEnum):
    """Ordered didactic steps guided by the GUI."""

    FRAMING_BASELINE = "framing_baseline"
    STAGE1_FOCUS = "stage1_focus"
    STAGE1_WHITE_BALANCE = "stage1_white_balance"
    STAGE1_EXPOSURE_GAIN = "stage1_exposure_gain"
    CAPTURE_A = "capture_a"
    CAPTURE_B = "capture_b"
    CAPTURE_C = "capture_c"
    CAPTURE_D = "capture_d"
    OPTIMIZE_AND_FINAL = "optimize_and_final"
    COMPLETE = "complete"


STEP_DESCRIPTIONS: dict[CalibrationStep, tuple[str, str]] = {
    CalibrationStep.FRAMING_BASELINE: (
        "1. Encuadre y Punto Inicial",
        "Siéntate frente a la cámara, centra tu rostro en el recuadre verde y pulsa "
        "'Guardar Punto Inicial' para registrar tu estado base (antes de calibrar).",
    ),
    CalibrationStep.STAGE1_FOCUS: (
        "2. Enfoque (Focus)",
        "Mira de frente hacia la lente sin moverte demasiado. Optimizaremos el enfoque "
        "manual midiendo la nitidez sobre tu rostro.",
    ),
    CalibrationStep.STAGE1_WHITE_BALANCE: (
        "3. Balance de Blancos (Hoja Blanca)",
        "Sostén una hoja blanca cubriendo el recuadre central. Asegúrate de que el "
        "semáforo marque VERDE (zona lineal 140-210 sin quemar) y pulsa Ejecutar.",
    ),
    CalibrationStep.STAGE1_EXPOSURE_GAIN: (
        "4. Exposición y Ganancia",
        "Baja la hoja blanca y haz un leve movimiento natural de cabeza/mano mientras "
        "balanceamos luminancia de piel, ruido y motion blur.",
    ),
    CalibrationStep.CAPTURE_A: (
        "5. Captura A — Hoja Blanca (10 frames)",
        "Sostén la hoja blanca en el recuadre central (semáforo VERDE) para corregir "
        "cualquier desvío residual en luz lineal.",
    ),
    CalibrationStep.CAPTURE_B: (
        "6. Captura B — Postura Normal (10 frames)",
        "Baja la hoja y mira naturalmente a la cámara en tu postura habitual de stream.",
    ),
    CalibrationStep.CAPTURE_C: (
        "7. Captura C — Acercamiento ~20 cm (5 frames)",
        "Acércate unos 20 cm hacia la cámara/pantalla para calibrar la protección de "
        "altas luces y evitar quemar la frente.",
    ),
    CalibrationStep.CAPTURE_D: (
        "8. Captura D — Giro Lateral ~45° (5 frames)",
        "Gira unos 45 grados o aléjate levemente para validar transiciones de sombra y "
        "ruido en el fondo.",
    ),
    CalibrationStep.OPTIMIZE_AND_FINAL: (
        "9. Optimizar LUT y Captura Final",
        "Calcularemos el 3D LUT (.cube 33x33x33), lo verificaremos en disco y tomaremos "
        "la captura final para compararla con tu Punto Inicial.",
    ),
    CalibrationStep.COMPLETE: (
        "10. Resultado Final y Comparativa",
        "Calibración completada. Revisa la comparativa Punto Inicial vs. Resultado Final, "
        "prueba la vista previa LUT en vivo o despliega los filtros en OBS.",
    ),
}


@dataclass(frozen=True, slots=True)
class GuiSessionConfig:
    """Configuration for a guided GUI calibration session."""

    profile_name: str = "dia"
    device: str | None = None
    style: ColorStyle = ColorStyle.NEUTRAL
    color_range: ColorRange = ColorRange.PARTIAL
    width: int = 1920
    height: int = 1080
    fps: int = 30
    demo_mode: bool = False
    demo_scene: str = "cool_blue_tint"
    output_dir: Path = Path("output")
    profiles_dir: Path = Path("profiles")
    backups_dir: Path = Path("backups")


@dataclass(frozen=True, slots=True)
class GuiSessionArtifacts:
    """Generated images, LUT, profile, and metrics produced by the GUI session."""

    initial_baseline_path: Path
    final_result_path: Path
    initial_vs_final_path: Path
    stage1: Stage1Result
    stage2: Stage2Result


@dataclass(frozen=True, slots=True)
class LiveFrameSample:
    """Annotated live camera sample returned to the GUI canvas."""

    raw_rgb: np.ndarray
    display_rgb: np.ndarray
    framing: FramingStatus | None
    white_sheet: WhiteSheetReport | None


def _save_rgb_png(path: Path, rgb: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, format="PNG")
    return path


class GuiCalibrationSession:
    """Stateful, GUI-toolkit-agnostic calibration controller with UVC rollback safety."""

    def __init__(
        self,
        config: GuiSessionConfig,
        *,
        controller_factory: Callable[[UVCDeviceInfo], UVCController] | None = None,
        frame_provider_factory: Callable[[UVCDeviceInfo, DecodeSettings], FrameProvider]
        | None = None,
    ) -> None:
        self.config = config
        self._ctrl_factory = controller_factory
        self._frame_factory = frame_provider_factory

        self.step: CalibrationStep = CalibrationStep.FRAMING_BASELINE
        self.device_info: UVCDeviceInfo | None = None
        self.controller: UVCController | None = None
        self.frames: FrameProvider | None = None

        self.initial_snapshot: UVCSnapshot | None = None
        self.backup_path: Path | None = None
        self.initial_baseline_rgb: np.ndarray | None = None
        self.initial_baseline_path: Path | None = None

        self._manual_reset_done = False
        self._focus_val: int | None = None
        self._focus_sharpness: float = 0.0
        self._wb_val: int | None = None
        self._wb_report: WhiteSheetReport | None = None
        self._stage1_result: Stage1Result | None = None

        self._captures: dict[str, np.ndarray] = {}
        self.artifacts: GuiSessionArtifacts | None = None
        self.live_lut_preview: bool = False
        self.completed: bool = False
        self.rolled_back: bool = False

    def start(self) -> UVCDeviceInfo:
        """Open camera/UVC handles, sync demo stage if enabled, and capture initial UVC backup."""
        if self.config.demo_mode:
            dev = UVCDeviceInfo(
                device_id="mock-c920-demo",
                name=f"Demo Virtual C920 ({self.config.demo_scene})",
                backend="mock",
            )
            decode = DecodeSettings(
                width=480,
                height=270,
                fps=30,
                color_range=self.config.color_range,
            )
            scene = DEFAULT_SYNTHETIC_SCENES.get(
                self.config.demo_scene,
                DEFAULT_SYNTHETIC_SCENES["cool_blue_tint"],
            )
            ctrl: UVCController = (
                self._ctrl_factory(dev)
                if self._ctrl_factory is not None
                else MockUVCController(device_info=dev, default_settle_ms=0)
            )
            frames: FrameProvider = (
                self._frame_factory(dev, decode)
                if self._frame_factory is not None
                else MockFrameProvider(ctrl, scene=scene, decode_settings=decode)
            )
        else:
            dev = resolve_device(self.config.device)
            decode = DecodeSettings(
                width=self.config.width,
                height=self.config.height,
                fps=self.config.fps,
                color_range=self.config.color_range,
            )
            ctrl = (
                self._ctrl_factory(dev)
                if self._ctrl_factory is not None
                else create_uvc_controller(dev)
            )
            frames = (
                self._frame_factory(dev, decode)
                if self._frame_factory is not None
                else PyAVFrameProvider(dev, decode_settings=decode)
            )

        self.device_info = dev
        logger.info(
            "Opening device '%s' (%s) | %dx%d@%d | Range=%s | Style=%s | Demo=%s",
            dev.name,
            dev.backend,
            decode.width,
            decode.height,
            decode.fps,
            decode.color_range.value,
            self.config.style.value,
            self.config.demo_mode,
        )

        ctrl.open()
        try:
            frames.open()
        except Exception:
            with suppress(Exception):
                ctrl.close()
            raise

        self.controller = ctrl
        self.frames = frames

        self.initial_snapshot = ctrl.snapshot()
        self.backup_path = UVCBackupManager(self.config.backups_dir).save_snapshot(
            self.initial_snapshot
        )
        logger.info(
            "Saved initial UVC backup (%d controls) -> %s",
            len(self.initial_snapshot.controls),
            self.backup_path,
        )
        self._sync_demo_stage()
        return dev

    def _sync_demo_stage(self) -> None:
        if not isinstance(self.frames, MockFrameProvider):
            return
        if self.step in (CalibrationStep.STAGE1_WHITE_BALANCE, CalibrationStep.CAPTURE_A):
            self.frames.stage = SyntheticStage.WHITE_SHEET
        elif self.step is CalibrationStep.CAPTURE_C:
            self.frames.stage = SyntheticStage.CLOSE_UP
        elif self.step is CalibrationStep.CAPTURE_D:
            self.frames.stage = SyntheticStage.SIDE_SHADOW
        else:
            self.frames.stage = SyntheticStage.NORMAL

    def _require_open(self) -> tuple[UVCController, FrameProvider]:
        if self.controller is None or self.frames is None:
            raise CalibrationError("GUI session is not started")
        return self.controller, self.frames

    def read_live_sample(
        self,
        *,
        countdown_text: str | None = None,
        max_display_width: int | None = 780,
    ) -> LiveFrameSample:
        """Read one frame, apply live LUT preview if toggled, and render didactic overlays."""
        _, frames = self._require_open()
        raw_rgb = frames.read_frame().rgb
        return self.render_live_sample(
            raw_rgb,
            countdown_text=countdown_text,
            max_display_width=max_display_width,
        )

    def render_live_sample(
        self,
        raw_rgb: np.ndarray,
        *,
        countdown_text: str | None = None,
        max_display_width: int | None = 780,
    ) -> LiveFrameSample:
        """Annotate an already-captured RGB frame for low-latency GUI display."""
        # Downscale first when rendering preview so LUT+Sharpen & overlays run at display res.
        preview_src = raw_rgb
        if max_display_width is not None and raw_rgb.shape[1] > max_display_width:
            import cv2

            scale = float(max_display_width) / float(raw_rgb.shape[1])
            new_h = max(24, int(round(raw_rgb.shape[0] * scale)))
            preview_src = cv2.resize(
                raw_rgb,
                (max_display_width, new_h),
                interpolation=cv2.INTER_LINEAR,
            )

        processed = preview_src
        if self.live_lut_preview and self.artifacts is not None:
            processed = apply_obs_pipeline(
                preview_src,
                self.artifacts.stage2.optimization.lut,
                self.artifacts.stage2.profile.obs_filter_settings,
                return_uint8=True,
            )

        framing: FramingStatus | None = None
        sheet: WhiteSheetReport | None = None

        if self.step in (CalibrationStep.STAGE1_WHITE_BALANCE, CalibrationStep.CAPTURE_A):
            mode = OverlayMode.WHITE_SHEET
            sheet = evaluate_white_sheet_roi(preview_src)
        elif self.step is CalibrationStep.COMPLETE:
            mode = OverlayMode.PREVIEW
            framing = analyze_framing(processed)
        else:
            mode = OverlayMode.COUNTDOWN if countdown_text else OverlayMode.FRAMING
            framing = analyze_framing(preview_src)

        banner = STEP_DESCRIPTIONS[self.step][0]
        if self.step is CalibrationStep.COMPLETE and self.live_lut_preview:
            banner = "Vista en vivo CON LUT + Sharpen (paridad OBS)"

        display = render_didactic_overlay(
            processed,
            mode=mode,
            framing=framing,
            white_sheet=sheet,
            countdown_text=countdown_text,
            status_banner=banner if self.step is not CalibrationStep.FRAMING_BASELINE else None,
            max_width=max_display_width,
        )
        return LiveFrameSample(
            raw_rgb=raw_rgb,
            display_rgb=display,
            framing=framing,
            white_sheet=sheet,
        )

    def _flush_count(self) -> int:
        # Hardware DirectShow buffers several frames per settle; mock needs minimal flush.
        return 2 if isinstance(self.frames, MockFrameProvider) else 10

    def capture_initial_baseline(self) -> Path:
        """Save raw initial baseline image before any UVC/LUT adjustments and advance to Focus."""
        _, frames = self._require_open()
        frames.flush_buffer(self._flush_count())
        baseline_float = frames.read_averaged_frames(5)
        baseline_u8 = np.clip(np.rint(baseline_float * 255.0), 0, 255).astype(np.uint8)
        framing = analyze_framing(baseline_u8)

        out_path = self.config.output_dir / f"{self.config.profile_name}_initial_baseline.png"
        _save_rgb_png(out_path, baseline_u8)

        self.initial_baseline_rgb = baseline_u8
        self.initial_baseline_path = out_path
        logger.info(
            "Captured INITIAL baseline -> %s | face_detected=%s | centered=%s | luma=%.3f",
            out_path,
            framing.face_roi.detected,
            framing.centered,
            framing.luma,
        )
        self.step = CalibrationStep.STAGE1_FOCUS
        self._sync_demo_stage()
        return out_path

    def run_focus_step(self) -> tuple[int | None, float]:
        """Reset digital controls to factory defaults and optimize hardware Focus."""
        ctrl, frames = self._require_open()
        flush_n = self._flush_count()
        if not self._manual_reset_done:
            ctrl.reset_to_clean_manual()
            self._manual_reset_done = True
            frames.flush_buffer(flush_n)
            logger.info("Disabled auto modes and reset digital controls to factory neutral")

        self._focus_val, self._focus_sharpness = calibrate_focus_step(
            ctrl, frames, flush_count=flush_n
        )
        logger.info(
            "Stage 1 Focus complete -> focus=%s | laplacian_sharpness=%.2f",
            self._focus_val,
            self._focus_sharpness,
        )
        self.step = CalibrationStep.STAGE1_WHITE_BALANCE
        self._sync_demo_stage()
        return self._focus_val, self._focus_sharpness

    def run_white_balance_step(self) -> tuple[int | None, WhiteSheetReport]:
        """Validate white-sheet anti-clipping exposure and optimize hardware White Balance."""
        ctrl, frames = self._require_open()
        self._sync_demo_stage()
        self._wb_val, self._wb_report = calibrate_white_balance_step(
            ctrl, frames, flush_count=self._flush_count()
        )
        logger.info(
            "Stage 1 White Balance complete -> wb=%sK | sheet_status=%s | rgb=%s | clip=%.2f%%",
            self._wb_val,
            self._wb_report.status,
            tuple(round(v, 1) for v in self._wb_report.mean_rgb_8bit),
            self._wb_report.clipped_fraction * 100.0,
        )
        self.step = CalibrationStep.STAGE1_EXPOSURE_GAIN
        self._sync_demo_stage()
        return self._wb_val, self._wb_report

    def run_exposure_gain_step(self) -> Stage1Result:
        """Optimize hardware Exposure and Gain balancing noise, motion blur, and skin luma."""
        ctrl, frames = self._require_open()
        self._sync_demo_stage()
        exp_val, gain_val, noise, blur, luma, clipped = calibrate_exposure_gain_step(
            ctrl,
            frames,
            sharp_baseline=max(1.0, self._focus_sharpness),
            flush_count=self._flush_count(),
        )
        snap = ctrl.snapshot()
        res = Stage1Result(
            focus_value=self._focus_val,
            white_balance_kelvin=self._wb_val,
            exposure_value=exp_val,
            gain_value=gain_val,
            focus_sharpness=self._focus_sharpness,
            white_sheet_report=self._wb_report,
            temporal_noise=noise,
            motion_blur=blur,
            skin_luma=luma,
            skin_clipped=clipped,
            applied_settings=UVCSettings(
                controls=snap.controls,
                settle_ms=ctrl.default_settle_ms,
            ),
        )
        self._stage1_result = res
        logger.info(
            "Stage 1 Exposure+Gain complete -> exp=%s | gain=%s | noise=%.4f | "
            "blur=%.3f | skin_luma=%.3f | clipped=%.2f%%",
            exp_val,
            gain_val,
            noise,
            blur,
            luma,
            clipped * 100.0,
        )
        self.step = CalibrationStep.CAPTURE_A
        self._sync_demo_stage()
        return res

    def capture_stage2_shot(self, shot_key: str) -> np.ndarray:
        """Capture and average burst frames for Stage 2 shot A, B, C, or D."""
        _, frames = self._require_open()
        key = shot_key.upper()
        counts = {"A": 10, "B": 10, "C": 5, "D": 5}
        next_step = {
            "A": CalibrationStep.CAPTURE_B,
            "B": CalibrationStep.CAPTURE_C,
            "C": CalibrationStep.CAPTURE_D,
            "D": CalibrationStep.OPTIMIZE_AND_FINAL,
        }
        if key not in counts:
            raise ValueError(f"Unknown Stage 2 shot {shot_key!r}; expected A, B, C, or D")

        self._sync_demo_stage()
        frames.flush_buffer(self._flush_count())
        averaged = frames.read_averaged_frames(counts[key])
        self._captures[key] = averaged

        if key == "A":
            rep = evaluate_white_sheet_roi(averaged)
            logger.info(
                "Captured Shot A (white_sheet, %df) -> status=%s | rgb=%s | clip=%.2f%%",
                counts[key],
                rep.status,
                tuple(round(v, 1) for v in rep.mean_rgb_8bit),
                rep.clipped_fraction * 100.0,
            )
        else:
            logger.info("Captured Shot %s (%d frames averaged)", key, counts[key])

        self.step = next_step[key]
        self._sync_demo_stage()
        return averaged

    def finalize_and_capture_result(self) -> GuiSessionArtifacts:
        """Build & verify .cube LUT, capture final processed image, and save comparison."""
        ctrl, frames = self._require_open()
        for key in ("A", "B", "C", "D"):
            if key not in self._captures:
                raise CalibrationError(f"Missing Stage 2 capture {key}")

        if self.initial_baseline_rgb is None or self.initial_baseline_path is None:
            self.capture_initial_baseline()

        assert self.initial_baseline_rgb is not None
        assert self.initial_baseline_path is not None

        bundle = FourCaptureBundle(
            white_sheet=self._captures["A"],
            normal=self._captures["B"],
            closeup=self._captures["C"],
            side_shadow=self._captures["D"],
        )
        profile_store = ProfileStore(self.config.profiles_dir)
        stage2 = run_stage2_lut_calibration(
            ctrl,
            bundle,
            profile_name=self.config.profile_name,
            output_dir=self.config.output_dir,
            profile_store=profile_store,
            style=self.config.style,
            decode_settings=frames.decode_settings,
        )

        # Capture fresh final frame in normal posture and apply clean-room OBS LUT + Sharpen
        self.step = CalibrationStep.COMPLETE
        self._sync_demo_stage()
        frames.flush_buffer(self._flush_count())
        final_raw = frames.read_averaged_frames(5)
        final_processed_u8 = apply_obs_pipeline(
            final_raw,
            stage2.optimization.lut,
            stage2.profile.obs_filter_settings,
            return_uint8=True,
        )

        final_path = self.config.output_dir / f"{self.config.profile_name}_final_result.png"
        _save_rgb_png(final_path, final_processed_u8)

        cmp_path = self.config.output_dir / f"{self.config.profile_name}_initial_vs_final.png"
        save_before_after_png(
            cmp_path,
            self.initial_baseline_rgb,
            final_processed_u8,
            left_label="PUNTO INICIAL (ANTES)",
            right_label="RESULTADO FINAL (UVC + LUT + SHARPEN)",
        )

        stage1 = self._stage1_result or Stage1Result(
            focus_value=self._focus_val,
            white_balance_kelvin=self._wb_val,
            exposure_value=None,
            gain_value=None,
            focus_sharpness=self._focus_sharpness,
            white_sheet_report=self._wb_report,
            temporal_noise=0.0,
            motion_blur=0.0,
            skin_luma=stage2.optimization.after_skin_luma,
            skin_clipped=stage2.optimization.after_closeup_clipped,
            applied_settings=stage2.profile.uvc_settings,
        )

        self.artifacts = GuiSessionArtifacts(
            initial_baseline_path=self.initial_baseline_path,
            final_result_path=final_path,
            initial_vs_final_path=cmp_path,
            stage1=stage1,
            stage2=stage2,
        )
        self.completed = True
        self.live_lut_preview = True

        opt = stage2.optimization
        logger.info(
            "Calibration COMPLETE -> LUT=%s (verified=%s) | WB_dE %.4f->%.4f | "
            "SkinLuma %.3f->%.3f | Clipped %.4f->%.4f | InitialVsFinal=%s",
            stage2.lut_path,
            stage2.cube_report.passed,
            opt.before_white_delta_e,
            opt.after_white_delta_e,
            opt.before_skin_luma,
            opt.after_skin_luma,
            opt.before_closeup_clipped,
            opt.after_closeup_clipped,
            cmp_path,
        )
        return self.artifacts

    def cancel_and_restore(self) -> bool:
        """Restore initial UVC snapshot if calibration did not complete, then close handles."""
        restored = False
        try:
            if (
                not self.completed
                and not self.rolled_back
                and self.controller is not None
                and self.initial_snapshot is not None
            ):
                try:
                    self.controller.restore_snapshot(self.initial_snapshot)
                    self.rolled_back = True
                    restored = True
                    logger.warning(
                        "Calibration cancelled before completion -> restored initial UVC snapshot"
                    )
                except UVCControlError as exc:
                    logger.error("Failed restoring initial UVC snapshot: %s", exc)
        finally:
            self.close()
        return restored

    def close(self) -> None:
        """Release camera frame stream and UVC controller handles cleanly."""
        if self.frames is not None:
            with suppress(Exception):
                self.frames.close()
            self.frames = None
        if self.controller is not None:
            with suppress(Exception):
                self.controller.close()
            self.controller = None
