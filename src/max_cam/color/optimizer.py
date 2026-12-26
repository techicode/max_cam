"""Parametric monotonic 3D LUT optimizer in Oklab + Rec.709 YCbCr skin space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from max_cam.color.cube import CUBE_DEFAULT_SIZE, identity_lut
from max_cam.color.obs_filters import apply_lut_trilinear, normalize_srgb_image
from max_cam.color.spaces import (
    linear_to_srgb,
    oklab_delta_e,
    oklab_to_srgb,
    srgb_to_linear,
    srgb_to_oklab,
    srgb_to_ycbcr_bt709,
)
from max_cam.models import ColorStyle


@dataclass(frozen=True, slots=True)
class FourCaptureBundle:
    """Four-stage averaged capture set (Stage 2) normalized to float32 [0, 1]."""

    white_sheet: np.ndarray
    normal: np.ndarray
    closeup: np.ndarray
    side_shadow: np.ndarray

    def __post_init__(self) -> None:
        for attr in ("white_sheet", "normal", "closeup", "side_shadow"):
            arr = normalize_srgb_image(getattr(self, attr))
            object.__setattr__(self, attr, arr)


@dataclass(frozen=True, slots=True)
class LUTOptimizationResult:
    """Optimized 33x33x33 LUT plus quantitative before/after metrics."""

    lut: np.ndarray
    style: ColorStyle
    recommended_sharpen: float
    wb_gains_linear: tuple[float, float, float]
    before_white_delta_e: float
    after_white_delta_e: float
    before_skin_luma: float
    after_skin_luma: float
    before_skin_angle_err: float
    after_skin_angle_err: float
    before_closeup_clipped: float
    after_closeup_clipped: float
    before_black_p02: float
    after_black_p02: float


@dataclass(frozen=True, slots=True)
class _LUTParams:
    black_lift: float
    shadow_slope_gain: float
    midtone_bias: float
    highlight_ceiling: float
    saturation: float
    warmth_rb: float


def _style_offsets(style: ColorStyle) -> tuple[float, float, float, float]:
    """Return subtle (warmth_bias, sat_mult, filmic_knee, sharpen) per --style preset."""
    if style is ColorStyle.WARM_NATURAL:
        return (0.025, 1.04, 0.0, 0.10)
    if style is ColorStyle.FILMIC:
        return (0.010, 0.98, 0.035, 0.09)
    return (0.0, 1.0, 0.0, 0.10)


def _compute_linear_wb_gains(white_sheet_srgb: np.ndarray) -> tuple[float, float, float]:
    """Estimate conservative linear-light white-balance multipliers from Capture A ROI."""
    h, w, _ = white_sheet_srgb.shape
    rh, rw = max(4, int(h * 0.36)), max(4, int(w * 0.36))
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    roi = white_sheet_srgb[y0 : y0 + rh, x0 : x0 + rw]
    lin_mean = np.mean(srgb_to_linear(roi), axis=(0, 1))
    g = max(1e-4, float(lin_mean[1]))
    raw_r = float(np.clip(g / max(1e-4, float(lin_mean[0])), 0.72, 1.40))
    raw_b = float(np.clip(g / max(1e-4, float(lin_mean[2])), 0.72, 1.40))
    # Preserve approximate perceptual luma when normalizing gains
    norm = 0.2126 * raw_r + 0.7152 * 1.0 + 0.0722 * raw_b
    return (raw_r / norm, 1.0 / norm, raw_b / norm)


def _build_monotonic_pchip_curve(
    shadow_slope_gain: float,
    midtone_bias: float,
    highlight_ceiling: float,
) -> PchipInterpolator:
    """Construct a strictly monotonic 1D sRGB tone curve with bounded shadow slope."""
    x_knots = np.array([0.0, 0.12, 0.42, 0.74, 1.0], dtype=np.float64)

    y0 = 0.0
    # Bound shadow slope at <= 1.35 to avoid amplifying 8-bit MJPEG shadow noise
    y1 = float(np.clip(0.12 * shadow_slope_gain, 0.06, 0.12 * 1.35))
    y2 = float(np.clip(0.42 + midtone_bias, y1 + 0.14, 0.62))
    y3 = float(np.clip(0.74 + midtone_bias * 0.45, y2 + 0.16, 0.88))
    y4 = float(np.clip(highlight_ceiling, max(y3 + 0.05, 0.90), 1.0))

    y_knots = np.array([y0, y1, y2, y3, y4], dtype=np.float64)
    return PchipInterpolator(x_knots, y_knots, extrapolate=False)


def _apply_parametric_transform(
    samples_srgb: np.ndarray,
    wb_gains: tuple[float, float, float],
    params: _LUTParams,
) -> np.ndarray:
    """Apply WB + black-point + monotonic PCHIP + deep-shadow chroma roll-off + saturation."""
    arr = np.clip(samples_srgb.astype(np.float64, copy=False), 0.0, 1.0)

    # 1. Linear white-balance neutralization + subtle style warmth
    lin = srgb_to_linear(arr)
    gains = np.array(
        [
            wb_gains[0] * (1.0 + params.warmth_rb),
            wb_gains[1],
            wb_gains[2] * (1.0 - params.warmth_rb),
        ],
        dtype=np.float64,
    )
    lin_wb = lin * gains
    # Soft filmic highlight compression in linear space above 0.80 so highlights never hard-clip
    over = np.maximum(0.0, lin_wb - 0.80)
    lin_wb = np.where(lin_wb > 0.80, 0.80 + over / (1.0 + 2.2 * over), lin_wb)
    srgb_wb = linear_to_srgb(np.clip(lin_wb, 0.0, 1.0)).astype(np.float64)

    # 2. Gentle black-point lift subtraction in sRGB before monotonic curve (preserves 0 & 1)
    if params.black_lift > 1e-5:
        srgb_wb = np.clip(
            (srgb_wb - params.black_lift * (1.0 - srgb_wb))
            / max(0.5, 1.0 - params.black_lift * 0.25),
            0.0,
            1.0,
        )

    # 3. Monotonic PCHIP tone curve (uniform across R, G, B)
    curve = _build_monotonic_pchip_curve(
        shadow_slope_gain=params.shadow_slope_gain,
        midtone_bias=params.midtone_bias,
        highlight_ceiling=params.highlight_ceiling,
    )
    toned = np.clip(curve(srgb_wb), 0.0, 1.0)

    # 4. Deep-shadow chroma roll-off (luma < 0.06) to suppress reddish/bluish shadow grain
    ycc = srgb_to_ycbcr_bt709(toned)
    luma = ycc[..., 0:1]
    shadow_t = np.clip(luma / 0.06, 0.0, 1.0)
    # Smoothstep from 0.45 chroma retention at luma=0 up to 1.0 at luma=0.06
    chroma_weight = 0.45 + 0.55 * (shadow_t * shadow_t * (3.0 - 2.0 * shadow_t))
    toned = luma + chroma_weight * (toned - luma)

    # 5. Perceptual Oklab saturation adjustment
    if abs(params.saturation - 1.0) > 1e-4:
        lab = srgb_to_oklab(toned)
        lab[..., 1:] *= params.saturation
        toned = oklab_to_srgb(lab)

    return np.clip(toned, 0.0, 1.0).astype(np.float32)


def _materialize_lut(
    wb_gains: tuple[float, float, float],
    params: _LUTParams,
    size: int = CUBE_DEFAULT_SIZE,
) -> np.ndarray:
    """Evaluate parametric transform on the 3D LUT grid and enforce strict monotonicity."""
    grid = identity_lut(size)
    lut = _apply_parametric_transform(grid.reshape(-1, 3), wb_gains, params).reshape(grid.shape)

    # Guarantee strict non-inversion along each primary axis against tiny cross-channel epsilons
    for axis in (0, 1, 2):
        lut[..., axis] = np.maximum.accumulate(lut[..., axis], axis=axis)

    return np.clip(lut, 0.0, 1.0).astype(np.float32)


def _subsample(pixels: np.ndarray, max_points: int = 256) -> np.ndarray:
    flat = pixels.reshape(-1, 3)
    if flat.shape[0] <= max_points:
        return flat
    stride = max(1, flat.shape[0] // max_points)
    return flat[::stride][:max_points]


def _sample_roi_pixels(img: np.ndarray, y0: float, y1: float, x0: float, x1: float) -> np.ndarray:
    h, w, _ = img.shape
    patch = img[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)]
    return _subsample(patch)


def optimize_lut_from_captures(
    captures: FourCaptureBundle,
    *,
    style: ColorStyle = ColorStyle.NEUTRAL,
    size: int = CUBE_DEFAULT_SIZE,
) -> LUTOptimizationResult:
    """Optimize a regularized 33x33x33 3D LUT in Oklab + YCbCr from 4 guided captures."""
    from max_cam.vision.metrics import (
        detect_face_roi,
        evaluate_skin_tone_ycbcr,
        evaluate_white_sheet_roi,
        extract_skin_pixels,
        skin_clipping_and_luma,
    )

    wb_gains = _compute_linear_wb_gains(captures.white_sheet)
    warmth_preset, sat_preset, filmic_knee, sharpen_rec = _style_offsets(style)

    # Extract representative sample sets for fast optimization
    white_samples = _sample_roi_pixels(captures.white_sheet, 0.32, 0.68, 0.32, 0.68)
    roi_b = detect_face_roi(captures.normal)
    skin_b = _subsample(extract_skin_pixels(captures.normal, roi=roi_b))
    dark_b = np.percentile(srgb_to_ycbcr_bt709(captures.normal)[..., 0], 2.0)
    dark_d = np.percentile(srgb_to_ycbcr_bt709(captures.side_shadow)[..., 0], 2.0)
    observed_black = float(min(dark_b, dark_d))

    roi_c = detect_face_roi(captures.closeup)
    closeup_face_px = _subsample(roi_c.slice_image(captures.closeup))

    # Sample dark/shadow pixels from Capture D for shadow noise/chroma stability
    ycc_d = srgb_to_ycbcr_bt709(captures.side_shadow)
    shadow_d_mask = ycc_d[..., 0] < 0.25
    shadow_d_px = _subsample(captures.side_shadow[shadow_d_mask])
    if shadow_d_px.shape[0] < 16:
        shadow_d_px = _subsample(captures.side_shadow)

    # Estimate initial black lift directly from observed veil above clean 0.025 floor
    init_black = float(np.clip((observed_black - 0.025) * 0.85, 0.0, 0.12))
    init_x = np.array([init_black, 1.0, 0.0, 0.96 - filmic_knee, sat_preset], dtype=np.float64)
    bounds = [
        (0.0, 0.14),    # black_lift
        (0.75, 1.25),   # shadow_slope_gain
        (-0.08, 0.10),  # midtone_bias
        (0.88, 1.00),   # highlight_ceiling
        (0.90, 1.12),   # saturation
    ]

    def _objective(vec: np.ndarray) -> float:
        p = _LUTParams(
            black_lift=float(np.clip(vec[0], *bounds[0])),
            shadow_slope_gain=float(np.clip(vec[1], *bounds[1])),
            midtone_bias=float(np.clip(vec[2], *bounds[2])),
            highlight_ceiling=float(np.clip(vec[3], *bounds[3])),
            saturation=float(np.clip(vec[4], *bounds[4])),
            warmth_rb=warmth_preset,
        )

        # 1. Capture A: white sheet neutrality in Oklab (a, b -> 0)
        w_out = _apply_parametric_transform(white_samples, wb_gains, p)
        w_lab = srgb_to_oklab(w_out)
        loss_wb = float(np.mean(w_lab[:, 1] ** 2 + w_lab[:, 2] ** 2)) * 18.0

        # 2. Capture B: target skin luma (~0.60 Rec.709) & natural YCbCr skin angle (~123 deg)
        s_out = _apply_parametric_transform(skin_b, wb_gains, p)
        s_ycc = srgb_to_ycbcr_bt709(s_out)
        skin_luma = float(np.mean(s_ycc[:, 0]))
        loss_skin_luma = (skin_luma - 0.60) ** 2 * 14.0

        cb = s_ycc[:, 1].astype(np.float64)
        cr = s_ycc[:, 2].astype(np.float64)
        angles = np.degrees(np.arctan2(cr, cb)) % 360.0
        target_angle = 123.0 + (2.0 if style is ColorStyle.WARM_NATURAL else 0.0)
        angle_diff = (angles - target_angle + 180.0) % 360.0 - 180.0
        loss_skin_angle = float(np.mean((angle_diff / 30.0) ** 2)) * 0.45

        # 3. Capture C: penalize highlight clipping (> 0.94) on close-up forehead/face
        c_out = _apply_parametric_transform(closeup_face_px, wb_gains, p)
        c_max = np.max(c_out, axis=-1)
        clip_excess = np.maximum(0.0, c_max - 0.94)
        loss_closeup = float(np.mean(clip_excess**2) * 30.0 + np.mean(c_max >= 0.98) * 3.5)

        # 4. Capture B & D: clean black floor near 0.028 without crushing shadow detail
        black_sample = np.full((1, 3), observed_black, dtype=np.float32)
        b_out = _apply_parametric_transform(black_sample, wb_gains, p)
        b_luma = float(srgb_to_ycbcr_bt709(b_out)[0, 0])
        crush_penalty = max(0.0, 0.022 - b_luma) ** 2 * 80.0
        loss_black = (b_luma - 0.028) ** 2 * 12.0 + crush_penalty

        d_out = _apply_parametric_transform(shadow_d_px, wb_gains, p)
        d_lab = srgb_to_oklab(d_out)
        loss_shadow_chroma = float(np.mean(d_lab[:, 1] ** 2 + d_lab[:, 2] ** 2)) * 1.5

        # 5. Gentle regularization toward neutral defaults
        loss_reg = (
            0.08 * (p.midtone_bias**2)
            + 0.05 * ((p.shadow_slope_gain - 1.0) ** 2)
            + 0.10 * ((p.saturation - sat_preset) ** 2)
        )

        return (
            loss_wb
            + loss_skin_luma
            + loss_skin_angle
            + loss_closeup
            + loss_black
            + loss_shadow_chroma
            + loss_reg
        )

    opt = minimize(_objective, init_x, method="Powell", options={"maxiter": 80, "ftol": 1e-4})
    best = opt.x
    best_params = _LUTParams(
        black_lift=float(np.clip(best[0], *bounds[0])),
        shadow_slope_gain=float(np.clip(best[1], *bounds[1])),
        midtone_bias=float(np.clip(best[2], *bounds[2])),
        highlight_ceiling=float(np.clip(best[3], *bounds[3])),
        saturation=float(np.clip(best[4], *bounds[4])),
        warmth_rb=warmth_preset,
    )

    lut = _materialize_lut(wb_gains, best_params, size=size)

    # Compute exact before/after metrics using the actual 3D trilinear LUT evaluator
    before_wb_rep = evaluate_white_sheet_roi(captures.white_sheet)
    after_white_img = apply_lut_trilinear(captures.white_sheet, lut, amount=1.0)
    after_normal_img = apply_lut_trilinear(captures.normal, lut, amount=1.0)
    after_closeup_img = apply_lut_trilinear(captures.closeup, lut, amount=1.0)

    # White sheet Oklab chroma delta E from pure neutral a=0, b=0
    before_w_lab = srgb_to_oklab(white_samples)
    after_w_lab = srgb_to_oklab(_sample_roi_pixels(after_white_img, 0.32, 0.68, 0.32, 0.68))
    before_w_neutral = before_w_lab.copy()
    before_w_neutral[:, 1:] = 0.0
    after_w_neutral = after_w_lab.copy()
    after_w_neutral[:, 1:] = 0.0

    before_white_de = float(np.mean(oklab_delta_e(before_w_lab, before_w_neutral)))
    after_white_de = float(np.mean(oklab_delta_e(after_w_lab, after_w_neutral)))
    _ = before_wb_rep

    before_skin_luma, _ = skin_clipping_and_luma(captures.normal, roi=roi_b)
    after_skin_luma, _ = skin_clipping_and_luma(after_normal_img, roi=roi_b)
    _, before_skin_err = evaluate_skin_tone_ycbcr(captures.normal, roi=roi_b)
    _, after_skin_err = evaluate_skin_tone_ycbcr(after_normal_img, roi=roi_b)
    _, before_closeup_clip = skin_clipping_and_luma(captures.closeup, roi=roi_c)
    _, after_closeup_clip = skin_clipping_and_luma(after_closeup_img, roi=roi_c)
    after_black_p02 = float(np.percentile(srgb_to_ycbcr_bt709(after_normal_img)[..., 0], 2.0))

    return LUTOptimizationResult(
        lut=lut,
        style=style,
        recommended_sharpen=sharpen_rec,
        wb_gains_linear=wb_gains,
        before_white_delta_e=before_white_de,
        after_white_delta_e=after_white_de,
        before_skin_luma=before_skin_luma,
        after_skin_luma=after_skin_luma,
        before_skin_angle_err=before_skin_err,
        after_skin_angle_err=after_skin_err,
        before_closeup_clipped=before_closeup_clip,
        after_closeup_clipped=after_closeup_clip,
        before_black_p02=float(dark_b),
        after_black_p02=after_black_p02,
    )
