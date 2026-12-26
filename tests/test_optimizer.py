"""Tests for parametric Oklab/PCHIP LUT optimizer and degraded-scene recovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from max_cam.capture import (
    DEFAULT_SYNTHETIC_SCENES,
    MockFrameProvider,
    SyntheticStage,
)
from max_cam.color import (
    FourCaptureBundle,
    apply_lut_trilinear,
    optimize_lut_from_captures,
    read_cube,
    verify_cube_file,
    versioned_lut_filename,
    write_cube,
)
from max_cam.color.spaces import srgb_to_ycbcr_bt709
from max_cam.models import ColorStyle, UVCControlName
from max_cam.uvc import MockUVCController
from max_cam.vision import skin_clipping_and_luma


def _capture_degraded_bundle(scene_key: str, *, wb_offset: int = 0) -> FourCaptureBundle:
    scene = DEFAULT_SYNTHETIC_SCENES[scene_key]
    with (
        MockUVCController(default_settle_ms=0) as ctrl,
        MockFrameProvider(ctrl, scene=scene) as frames,
    ):
        ctrl.reset_to_clean_manual()
        ctrl.set_control(UVCControlName.FOCUS, scene.optimal_focus)
        ctrl.set_control(
            UVCControlName.WHITE_BALANCE,
            int(scene.ambient_wb_kelvin) + wb_offset,
        )
        ctrl.set_control(UVCControlName.EXPOSURE, int(scene.optimal_exposure))
        ctrl.set_control(UVCControlName.GAIN, 10)

        frames.stage = SyntheticStage.WHITE_SHEET
        a = frames.read_averaged_frames(6)
        frames.stage = SyntheticStage.NORMAL
        b = frames.read_averaged_frames(6)
        frames.stage = SyntheticStage.CLOSE_UP
        c = frames.read_averaged_frames(4)
        frames.stage = SyntheticStage.SIDE_SHADOW
        d = frames.read_averaged_frames(4)
    return FourCaptureBundle(white_sheet=a, normal=b, closeup=c, side_shadow=d)


def test_optimizer_fixes_cool_blue_tint_and_passes_disk_cube_verification(tmp_path: Path) -> None:
    """Optimizer reduces white-sheet Oklab chroma error and exports valid 33x33x33 .cube."""
    bundle = _capture_degraded_bundle("cool_blue_tint", wb_offset=-900)
    result = optimize_lut_from_captures(bundle, style=ColorStyle.NEUTRAL)

    assert result.after_white_delta_e < result.before_white_delta_e * 0.45
    assert 0.50 <= result.after_skin_luma <= 0.72
    assert 0.08 <= result.recommended_sharpen <= 0.12

    cube_path = tmp_path / versioned_lut_filename("cool_test")
    report = write_cube(cube_path, result.lut, verify=True)
    assert report is not None and report.passed

    reloaded = read_cube(cube_path)
    report2 = verify_cube_file(cube_path)
    assert report2.passed

    # Applying the reloaded .cube reduces Oklab color error on the raw white sheet
    corrected_sheet = apply_lut_trilinear(bundle.white_sheet, reloaded)
    raw_rb_err = float(
        abs(np.mean(bundle.white_sheet[..., 0]) - np.mean(bundle.white_sheet[..., 2]))
    )
    corr_rb_err = float(abs(np.mean(corrected_sheet[..., 0]) - np.mean(corrected_sheet[..., 2])))
    assert corr_rb_err < raw_rb_err * 0.35


def test_optimizer_removes_washed_grey_veil_and_protects_closeup_highlights(tmp_path: Path) -> None:
    """Optimizer lowers lifted black veil without crushing and reduces close-up clipping."""
    bundle = _capture_degraded_bundle("washed_grey_veil")
    # Inject a bright close-up highlight spike to stress Capture C highlight roll-off
    hot_closeup = np.clip(bundle.closeup * 1.28, 0.0, 1.0)
    stressed = FourCaptureBundle(
        white_sheet=bundle.white_sheet,
        normal=bundle.normal,
        closeup=hot_closeup,
        side_shadow=bundle.side_shadow,
    )

    result = optimize_lut_from_captures(stressed, style=ColorStyle.FILMIC)
    cube_path = tmp_path / "filmic.cube"
    report = write_cube(cube_path, result.lut, verify=True)
    assert report is not None and report.passed

    # Washed grey veil black point (~0.085) is pulled down cleanly toward target ~0.028
    assert result.after_black_p02 < result.before_black_p02 - 0.025
    assert result.after_black_p02 >= 0.01

    # Highlight clipping in close-up is reduced or zeroed after applying reloaded .cube
    reloaded = read_cube(cube_path)
    corrected_closeup = apply_lut_trilinear(stressed.closeup, reloaded)
    _, before_clip = skin_clipping_and_luma(stressed.closeup)
    _, after_clip = skin_clipping_and_luma(corrected_closeup)
    assert after_clip <= before_clip


@pytest.mark.parametrize("style", [ColorStyle.NEUTRAL, ColorStyle.WARM_NATURAL, ColorStyle.FILMIC])
def test_optimizer_presets_produce_valid_monotonic_luts(
    tmp_path: Path,
    style: ColorStyle,
) -> None:
    """All --style presets yield valid 33x33x33 monotonic LUTs with deep-shadow chroma control."""
    bundle = _capture_degraded_bundle("low_exposure_noise")
    result = optimize_lut_from_captures(bundle, style=style)
    cube_path = tmp_path / f"{style.value}.cube"
    report = write_cube(cube_path, result.lut, verify=True)
    assert report is not None and report.passed

    # Deep-shadow chroma roll-off keeps near-black noisy input desaturated
    deep_shadow = np.array([[[0.04, 0.01, 0.01], [0.01, 0.01, 0.04]]], dtype=np.float32)
    out = apply_lut_trilinear(deep_shadow, result.lut)
    ycc = srgb_to_ycbcr_bt709(out)
    in_ycc = srgb_to_ycbcr_bt709(deep_shadow)
    assert float(np.mean(np.abs(ycc[..., 1:]))) < float(np.mean(np.abs(in_ycc[..., 1:])))
