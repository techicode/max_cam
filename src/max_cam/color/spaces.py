"""Vectorized color space transforms: sRGB, Linear RGB, Oklab, and Rec.709 YCbCr."""

from __future__ import annotations

import numpy as np

# ITU-R BT.709 luma weights (D65)
_KR_709 = 0.2126
_KG_709 = 0.7152
_KB_709 = 0.0722
_CB_SCALE_709 = 2.0 * (1.0 - _KB_709)  # 1.8556
_CR_SCALE_709 = 2.0 * (1.0 - _KR_709)  # 1.5748

_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


# Nominal skin-tone vectorscope angle in YCbCr (atan2(Cr, Cb) in degrees)
SKIN_TONE_TARGET_ANGLE_DEG = 123.0


def _validate_rgb_array(arr: np.ndarray) -> tuple[np.ndarray, np.dtype]:
    data = np.asarray(arr)
    if data.ndim < 1 or data.shape[-1] != 3:
        raise ValueError(f"Expected array with trailing RGB/color axis of size 3, got {data.shape}")
    out_dtype = np.float64 if data.dtype == np.float64 else np.float32
    return data.astype(np.float64, copy=False), out_dtype


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] sRGB values to linear-light RGB (IEC 61966-2-1)."""
    x, out_dtype = _validate_rgb_array(srgb)
    x_clipped = np.clip(x, 0.0, 1.0)
    linear = np.where(
        x_clipped <= 0.04045,
        x_clipped / 12.92,
        ((x_clipped + 0.055) / 1.055) ** 2.4,
    )
    return linear.astype(out_dtype, copy=False)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] linear-light RGB values to sRGB (IEC 61966-2-1)."""
    x, out_dtype = _validate_rgb_array(linear)
    x_clipped = np.clip(x, 0.0, 1.0)
    srgb = np.where(
        x_clipped <= 0.0031308,
        12.92 * x_clipped,
        1.055 * (np.power(x_clipped, 1.0 / 2.4)) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(out_dtype, copy=False)


def linear_rgb_to_oklab(linear_rgb: np.ndarray) -> np.ndarray:
    """Convert linear sRGB (..., 3) to perceptual Oklab (L, a, b)."""
    rgb, out_dtype = _validate_rgb_array(linear_rgb)
    lms = rgb @ _M1.T
    lms_cbrt = np.cbrt(lms)
    oklab = lms_cbrt @ _M2.T
    return oklab.astype(out_dtype, copy=False)


def oklab_to_linear_rgb(oklab: np.ndarray) -> np.ndarray:
    """Convert Oklab (L, a, b) (..., 3) back to linear sRGB."""
    lab, out_dtype = _validate_rgb_array(oklab)
    lms_cbrt = lab @ _M2_INV.T
    lms = lms_cbrt * lms_cbrt * lms_cbrt
    rgb = lms @ _M1_INV.T
    return rgb.astype(out_dtype, copy=False)


def srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] sRGB directly to Oklab."""
    return linear_rgb_to_oklab(srgb_to_linear(srgb))


def oklab_to_srgb(oklab: np.ndarray) -> np.ndarray:
    """Convert Oklab directly to clamped [0, 1] sRGB."""
    return linear_to_srgb(oklab_to_linear_rgb(oklab))


def oklab_delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Perceptual Euclidean distance in Oklab space."""
    a, out_dtype = _validate_rgb_array(lab_a)
    b, _ = _validate_rgb_array(lab_b)
    diff = a - b
    return np.sqrt(np.sum(diff * diff, axis=-1)).astype(out_dtype, copy=False)


def srgb_to_ycbcr_bt709(srgb: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] sRGB to normalized BT.709 (Y in [0, 1], Cb/Cr in [-0.5, 0.5])."""
    rgb, out_dtype = _validate_rgb_array(srgb)
    rgb = np.clip(rgb, 0.0, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    y = _KR_709 * r + _KG_709 * g + _KB_709 * b
    cb = (b - y) / _CB_SCALE_709
    cr = (r - y) / _CR_SCALE_709
    return np.stack((y, cb, cr), axis=-1).astype(out_dtype, copy=False)


def skin_tone_angle_deg(srgb: np.ndarray) -> np.ndarray:
    """Return YCbCr chroma angle in degrees [0, 360) for skin-tone validation (~123 deg)."""
    ycbcr = srgb_to_ycbcr_bt709(srgb)
    cb = ycbcr[..., 1].astype(np.float64)
    cr = ycbcr[..., 2].astype(np.float64)
    angle = np.degrees(np.arctan2(cr, cb)) % 360.0
    return angle.astype(np.float32 if np.asarray(srgb).dtype != np.float64 else np.float64)
