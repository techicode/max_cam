"""Hardware-agnostic Stage 1 (UVC) and Stage 2 (4-capture LUT) calibration pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from max_cam.calibration.store import ProfileStore, UVCBackupManager
from max_cam.capture.base import FrameProvider
from max_cam.capture.mock import DEFAULT_SYNTHETIC_SCENES, MockFrameProvider, SyntheticStage
from max_cam.color import (
    CubeValidationReport,
    FourCaptureBundle,
    LUTOptimizationResult,
    apply_obs_pipeline,
    optimize_lut_from_captures,
    save_before_after_png,
    versioned_lut_filename,
    write_cube,
)
from max_cam.models import (
    ColorRange,
    ColorStyle,
    DecodeSettings,
    OBSFilterSettings,
    ProfileConfig,
    UVCControlName,
    UVCSettings,
)
from max_cam.uvc.base import UVCController
from max_cam.uvc.mock import MockUVCController
from max_cam.vision import (
    WhiteSheetReport,
    detect_face_roi,
    evaluate_white_sheet_roi,
    laplacian_sharpness,
    motion_blur_score,
    skin_clipping_and_luma,
    temporal_noise_std,
)


@dataclass(frozen=True, slots=True)
class Stage1Result:
    """Results from sequential hardware UVC optimization (Focus, WB, Exposure, Gain)."""

    focus_value: int | None
    white_balance_kelvin: int | None
    exposure_value: int | None
    gain_value: int | None
    focus_sharpness: float
    white_sheet_report: WhiteSheetReport | None
    temporal_noise: float
    motion_blur: float
    skin_luma: float
    skin_clipped: float
    applied_settings: UVCSettings


@dataclass(frozen=True, slots=True)
class Stage2Result:
    """Results from 4-capture LUT optimization, disk verification, and profile save."""

    profile: ProfileConfig
    profile_path: Path
    lut_path: Path
    before_after_path: Path
    cube_report: CubeValidationReport
    optimization: LUTOptimizationResult


@dataclass(frozen=True, slots=True)
class SimulationReport:
    """End-to-end synthetic calibration report."""

    scene_name: str
    stage1: Stage1Result
    stage2: Stage2Result


def _set_and_flush(
    controller: UVCController,
    frames: FrameProvider,
    control: UVCControlName,
    value: int,
    flush_count: int = 2,
) -> int:
    state = controller.set_control(control, value, is_auto=False)
    frames.flush_buffer(flush_count)
    return state.value


def _calibrate_focus(
    controller: UVCController,
    frames: FrameProvider,
    flush_count: int,
) -> tuple[int | None, float]:
    specs = controller.get_specs()
    if UVCControlName.FOCUS not in specs:
        frame = frames.read_frame().rgb
        return None, laplacian_sharpness(frame)

    spec = specs[UVCControlName.FOCUS]
    coarse_pts = sorted({spec.clamp_and_snap(int(v)) for v in np.linspace(
        spec.min_value, spec.max_value, 9
    )})

    best_focus = spec.default
    best_sharp = -1.0
    for val in coarse_pts:
        applied = _set_and_flush(controller, frames, UVCControlName.FOCUS, val, flush_count)
        img = frames.read_frame().rgb
        roi = detect_face_roi(img)
        score = laplacian_sharpness(img, roi=roi)
        if score > best_sharp:
            best_sharp = score
            best_focus = applied

    # Local refinement around best coarse focus using step-level golden/neighborhood search
    step = spec.step
    span = max(step * 4, (spec.max_value - spec.min_value) // 8)
    lo = spec.clamp_and_snap(best_focus - span)
    hi = spec.clamp_and_snap(best_focus + span)
    tested = set(coarse_pts)
    candidates = [spec.clamp_and_snap(v) for v in range(lo, hi + 1, step)]
    for val in candidates:
        if val in tested:
            continue
        tested.add(val)
        applied = _set_and_flush(controller, frames, UVCControlName.FOCUS, val, flush_count)
        img = frames.read_frame().rgb
        roi = detect_face_roi(img)
        score = laplacian_sharpness(img, roi=roi)
        if score > best_sharp:
            best_sharp = score
            best_focus = applied

    _set_and_flush(controller, frames, UVCControlName.FOCUS, best_focus, flush_count)
    return best_focus, best_sharp


def _ensure_white_sheet_linear_exposure(
    controller: UVCController,
    frames: FrameProvider,
    flush_count: int,
) -> WhiteSheetReport:
    specs = controller.get_specs()
    report = evaluate_white_sheet_roi(frames.read_frame().rgb)
    if UVCControlName.EXPOSURE not in specs:
        return report

    exp_spec = specs[UVCControlName.EXPOSURE]
    current_exp = controller.get_control(UVCControlName.EXPOSURE).value
    for _ in range(8):
        if report.in_linear_zone:
            break
        if report.status == "overexposed" and current_exp > exp_spec.min_value:
            current_exp = _set_and_flush(
                controller,
                frames,
                UVCControlName.EXPOSURE,
                current_exp - exp_spec.step,
                flush_count,
            )
        elif report.status == "underexposed" and current_exp < exp_spec.max_value:
            current_exp = _set_and_flush(
                controller,
                frames,
                UVCControlName.EXPOSURE,
                current_exp + exp_spec.step,
                flush_count,
            )
        else:
            break
        report = evaluate_white_sheet_roi(frames.read_frame().rgb)
    return report


def _calibrate_white_balance(
    controller: UVCController,
    frames: FrameProvider,
    flush_count: int,
) -> tuple[int | None, WhiteSheetReport]:
    report = _ensure_white_sheet_linear_exposure(controller, frames, flush_count)
    specs = controller.get_specs()
    if UVCControlName.WHITE_BALANCE not in specs:
        return None, report

    spec = specs[UVCControlName.WHITE_BALANCE]
    lo, hi = spec.min_value, spec.max_value
    best_wb = spec.default
    best_err = float("inf")
    best_report = report

    # Coarse 1D scan followed by local narrowing around optimal Kelvin
    coarse = sorted({spec.clamp_and_snap(int(v)) for v in np.linspace(lo, hi, 9)})
    for val in coarse:
        applied = _set_and_flush(controller, frames, UVCControlName.WHITE_BALANCE, val, flush_count)
        rep = evaluate_white_sheet_roi(frames.read_frame().rgb)
        r, g, b = rep.mean_rgb_8bit
        err = abs(r - b) + 0.35 * abs(g - 0.5 * (r + b))
        if err < best_err:
            best_err = err
            best_wb = applied
            best_report = rep

    # Narrow 1D sweep around coarse winner
    step_span = max(spec.step * 4, (hi - lo) // 10)
    fine_lo = spec.clamp_and_snap(best_wb - step_span)
    fine_hi = spec.clamp_and_snap(best_wb + step_span)
    fine_pts = sorted({spec.clamp_and_snap(int(v)) for v in np.linspace(fine_lo, fine_hi, 9)})
    for val in fine_pts:
        applied = _set_and_flush(controller, frames, UVCControlName.WHITE_BALANCE, val, flush_count)
        rep = evaluate_white_sheet_roi(frames.read_frame().rgb)
        r, g, b = rep.mean_rgb_8bit
        err = abs(r - b) + 0.35 * abs(g - 0.5 * (r + b))
        if err < best_err:
            best_err = err
            best_wb = applied
            best_report = rep

    _set_and_flush(controller, frames, UVCControlName.WHITE_BALANCE, best_wb, flush_count)
    return best_wb, best_report


def _calibrate_exposure_and_gain(
    controller: UVCController,
    frames: FrameProvider,
    *,
    sharp_baseline: float,
    flush_count: int,
) -> tuple[int | None, int | None, float, float, float, float]:
    specs = controller.get_specs()
    has_exp = UVCControlName.EXPOSURE in specs
    has_gain = UVCControlName.GAIN in specs

    if not has_exp and not has_gain:
        seq = [frames.read_frame().rgb for _ in range(3)]
        luma, clipped = skin_clipping_and_luma(seq[-1])
        return None, None, temporal_noise_std(seq), motion_blur_score(seq[-1]), luma, clipped

    exp_candidates: list[int | None]
    if has_exp:
        es = specs[UVCControlName.EXPOSURE]
        # Explore bounded exposure neighborhood avoiding ultra-slow shutter blur
        raw_exps = [
            es.clamp_and_snap(v)
            for v in range(max(es.min_value, -8), min(es.max_value, -3) + 1, es.step)
        ]
        exp_candidates = list(dict.fromkeys(raw_exps)) or [es.default]
    else:
        exp_candidates = [None]

    gain_candidates: list[int | None]
    if has_gain:
        gs = specs[UVCControlName.GAIN]
        raw_gains = [gs.clamp_and_snap(v) for v in (0, 15, 35, 65)]
        gain_candidates = list(dict.fromkeys(raw_gains))
    else:
        gain_candidates = [None]

    best_score = float("inf")
    best_exp: int | None = None
    best_gain: int | None = None
    best_metrics = (0.0, 0.0, 0.60, 0.0)

    for exp_val in exp_candidates:
        if exp_val is not None:
            _set_and_flush(controller, frames, UVCControlName.EXPOSURE, exp_val, flush_count)
        for gain_val in gain_candidates:
            if gain_val is not None:
                _set_and_flush(controller, frames, UVCControlName.GAIN, gain_val, flush_count)

            seq = [frames.read_frame().rgb for _ in range(3)]
            roi = detect_face_roi(seq[-1])
            noise = temporal_noise_std(seq)
            blur = motion_blur_score(seq[-1], roi=roi, sharp_reference=sharp_baseline)
            luma, clipped = skin_clipping_and_luma(seq[-1], roi=roi)

            # Target skin luma 0.55-0.68, <0.5% clipped face pixels, low noise & blur
            luma_penalty = 0.0
            if luma < 0.55:
                luma_penalty = (0.55 - luma) ** 2 * 35.0
            elif luma > 0.68:
                luma_penalty = (luma - 0.68) ** 2 * 40.0
            else:
                luma_penalty = (luma - 0.61) ** 2 * 3.0

            clip_penalty = max(0.0, clipped - 0.004) * 50.0 + clipped * 4.0
            total_cost = luma_penalty + clip_penalty + noise * 18.0 + blur * 2.5

            if total_cost < best_score:
                best_score = total_cost
                best_exp = exp_val
                best_gain = gain_val
                best_metrics = (noise, blur, luma, clipped)

    if best_exp is not None:
        _set_and_flush(controller, frames, UVCControlName.EXPOSURE, best_exp, flush_count)
    if best_gain is not None:
        _set_and_flush(controller, frames, UVCControlName.GAIN, best_gain, flush_count)

    return best_exp, best_gain, *best_metrics


def calibrate_focus_step(
    controller: UVCController,
    frames: FrameProvider,
    *,
    flush_count: int = 2,
) -> tuple[int | None, float]:
    """Run hardware Focus coarse+fine search around face ROI."""
    return _calibrate_focus(controller, frames, flush_count)


def calibrate_white_balance_step(
    controller: UVCController,
    frames: FrameProvider,
    *,
    flush_count: int = 2,
) -> tuple[int | None, WhiteSheetReport]:
    """Run anti-clipping exposure pre-check and 1D Kelvin White Balance search."""
    return _calibrate_white_balance(controller, frames, flush_count)


def calibrate_exposure_gain_step(
    controller: UVCController,
    frames: FrameProvider,
    *,
    sharp_baseline: float,
    flush_count: int = 2,
) -> tuple[int | None, int | None, float, float, float, float]:
    """Run bounded Exposure + Gain optimization balancing noise, blur, and skin luma."""
    return _calibrate_exposure_and_gain(
        controller,
        frames,
        sharp_baseline=sharp_baseline,
        flush_count=flush_count,
    )


def run_stage1_uvc_calibration(
    controller: UVCController,
    frames: FrameProvider,
    *,
    on_stage_switch: Callable[[str], None] | None = None,
    flush_count: int = 2,
) -> Stage1Result:
    """Execute sequential Stage 1 UVC calibration: Reset -> Focus -> WB -> Exposure+Gain."""
    controller.reset_to_clean_manual()
    frames.flush_buffer(flush_count)

    if on_stage_switch is not None:
        on_stage_switch("focus")
    focus_val, sharp_score = _calibrate_focus(controller, frames, flush_count)

    if on_stage_switch is not None:
        on_stage_switch("white_sheet")
    wb_val, wb_report = _calibrate_white_balance(controller, frames, flush_count)

    if on_stage_switch is not None:
        on_stage_switch("normal")
    exp_val, gain_val, noise, blur, luma, clipped = _calibrate_exposure_and_gain(
        controller,
        frames,
        sharp_baseline=sharp_score,
        flush_count=flush_count,
    )

    snap = controller.snapshot()
    applied = UVCSettings(
        controls=snap.controls,
        settle_ms=controller.default_settle_ms,
    )
    return Stage1Result(
        focus_value=focus_val,
        white_balance_kelvin=wb_val,
        exposure_value=exp_val,
        gain_value=gain_val,
        focus_sharpness=sharp_score,
        white_sheet_report=wb_report,
        temporal_noise=noise,
        motion_blur=blur,
        skin_luma=luma,
        skin_clipped=clipped,
        applied_settings=applied,
    )


def run_stage2_lut_calibration(
    controller: UVCController,
    captures: FourCaptureBundle,
    *,
    profile_name: str,
    output_dir: Path,
    profile_store: ProfileStore,
    style: ColorStyle = ColorStyle.NEUTRAL,
    decode_settings: DecodeSettings | None = None,
) -> Stage2Result:
    """Optimize LUT from 4 captures, verify exported .cube on disk, render preview, save profile."""
    opt = optimize_lut_from_captures(captures, style=style)
    obs_settings = OBSFilterSettings(lut_amount=1.0, sharpen=opt.recommended_sharpen)

    output_dir.mkdir(parents=True, exist_ok=True)
    lut_path = output_dir / versioned_lut_filename(profile_name)
    cube_report = write_cube(
        lut_path,
        opt.lut,
        title=f"AutoCamCal-OBS ({profile_name})",
        verify=True,
    )
    assert cube_report is not None

    after_normal = apply_obs_pipeline(captures.normal, opt.lut, obs_settings)
    before_after_path = output_dir / f"{profile_name}_before_after.png"
    save_before_after_png(before_after_path, captures.normal, after_normal)

    snap = controller.snapshot()
    profile = ProfileConfig(
        name=profile_name,
        device_id=controller.device_info.device_id,
        device_name=controller.device_info.name,
        style=style,
        uvc_settings=UVCSettings(controls=snap.controls, settle_ms=controller.default_settle_ms),
        decode_settings=decode_settings or DecodeSettings(),
        lut_path=str(lut_path),
        obs_filter_settings=obs_settings,
    )
    profile_path = profile_store.save(profile)

    return Stage2Result(
        profile=profile,
        profile_path=profile_path,
        lut_path=lut_path,
        before_after_path=before_after_path,
        cube_report=cube_report,
        optimization=opt,
    )


def run_simulation(
    *,
    scene_name: str = "cool_blue_tint",
    profile_name: str = "simulate",
    style: ColorStyle = ColorStyle.NEUTRAL,
    color_range: ColorRange = ColorRange.PARTIAL,
    output_dir: Path = Path("output/simulate"),
    profiles_dir: Path | None = None,
    backups_dir: Path | None = None,
) -> SimulationReport:
    """Run full Stage 1 + Stage 2 synthetic calibration without hardware or OBS."""
    scene = DEFAULT_SYNTHETIC_SCENES.get(scene_name)
    if scene is None:
        valid = ", ".join(sorted(DEFAULT_SYNTHETIC_SCENES))
        raise ValueError(f"Unknown synthetic scene {scene_name!r}; expected one of: {valid}")

    decode = DecodeSettings(width=320, height=180, fps=30, color_range=color_range)
    profile_store = ProfileStore(profiles_dir or (output_dir / "profiles"))
    backup_mgr = UVCBackupManager(backups_dir or (output_dir / "backups"))

    with (
        MockUVCController(default_settle_ms=0) as ctrl,
        MockFrameProvider(ctrl, scene=scene, decode_settings=decode) as frames,
    ):
        backup_mgr.save_snapshot(ctrl.snapshot())

        def _switch(stage_key: str) -> None:
            if stage_key == "white_sheet":
                frames.stage = SyntheticStage.WHITE_SHEET
            else:
                frames.stage = SyntheticStage.NORMAL

        stage1 = run_stage1_uvc_calibration(ctrl, frames, on_stage_switch=_switch, flush_count=1)

        frames.stage = SyntheticStage.WHITE_SHEET
        cap_a = frames.read_averaged_frames(10)
        frames.stage = SyntheticStage.NORMAL
        cap_b = frames.read_averaged_frames(10)
        frames.stage = SyntheticStage.CLOSE_UP
        cap_c = frames.read_averaged_frames(5)
        frames.stage = SyntheticStage.SIDE_SHADOW
        cap_d = frames.read_averaged_frames(5)

        bundle = FourCaptureBundle(
            white_sheet=cap_a,
            normal=cap_b,
            closeup=cap_c,
            side_shadow=cap_d,
        )
        stage2 = run_stage2_lut_calibration(
            ctrl,
            bundle,
            profile_name=profile_name,
            output_dir=output_dir,
            profile_store=profile_store,
            style=style,
            decode_settings=decode,
        )

    return SimulationReport(scene_name=scene.name, stage1=stage1, stage2=stage2)
