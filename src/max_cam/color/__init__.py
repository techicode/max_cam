"""Color space transforms, clean-room OBS filters, .cube I/O, and comparison previews."""

from __future__ import annotations

from max_cam.color.cube import (
    CUBE_DEFAULT_SIZE,
    CubeValidationReport,
    identity_lut,
    read_cube,
    verify_cube_file,
    versioned_lut_filename,
    write_cube,
)
from max_cam.color.obs_filters import (
    apply_lut_trilinear,
    apply_obs_pipeline,
    apply_sharpen,
)
from max_cam.color.optimizer import (
    FourCaptureBundle,
    LUTOptimizationResult,
    optimize_lut_from_captures,
)
from max_cam.color.preview_image import render_before_after, save_before_after_png
from max_cam.color.spaces import (
    SKIN_TONE_TARGET_ANGLE_DEG,
    linear_rgb_to_oklab,
    linear_to_srgb,
    oklab_delta_e,
    oklab_to_linear_rgb,
    oklab_to_srgb,
    skin_tone_angle_deg,
    srgb_to_linear,
    srgb_to_oklab,
    srgb_to_ycbcr_bt709,
)

__all__ = [
    "CUBE_DEFAULT_SIZE",
    "CubeValidationReport",
    "FourCaptureBundle",
    "LUTOptimizationResult",
    "SKIN_TONE_TARGET_ANGLE_DEG",
    "apply_lut_trilinear",
    "apply_obs_pipeline",
    "apply_sharpen",
    "identity_lut",
    "linear_rgb_to_oklab",
    "linear_to_srgb",
    "oklab_delta_e",
    "oklab_to_linear_rgb",
    "oklab_to_srgb",
    "optimize_lut_from_captures",
    "read_cube",
    "render_before_after",
    "save_before_after_png",
    "skin_tone_angle_deg",
    "srgb_to_linear",
    "srgb_to_oklab",
    "srgb_to_ycbcr_bt709",
    "verify_cube_file",
    "versioned_lut_filename",
    "write_cube",
]
