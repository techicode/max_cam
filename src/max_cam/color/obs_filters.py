"""Clean-room Python/NumPy implementation of OBS 3D LUT and Sharpen filters."""

from __future__ import annotations

import numpy as np

from max_cam.models import OBSFilterSettings


def normalize_srgb_image(image: np.ndarray) -> np.ndarray:
    """Normalize a uint8 [0, 255] or float [0, 1] RGB array to float32 [0.0, 1.0]."""
    arr = np.asarray(image)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected image with trailing channel axis of size 3, got {arr.shape}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)


def validate_lut_array(lut: np.ndarray) -> np.ndarray:
    """Validate that a 3D LUT has shape (N, N, N, 3) with N >= 2 and finite values."""
    arr = np.asarray(lut, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[3] != 3:
        raise ValueError(f"Expected 4D LUT of shape (N, N, N, 3), got {arr.shape}")
    n = arr.shape[0]
    if n < 2 or arr.shape[1] != n or arr.shape[2] != n:
        raise ValueError(f"LUT grid must be cubic with N >= 2, got {arr.shape[:3]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("LUT contains NaN or Inf values")
    return arr


def apply_lut_trilinear(
    image: np.ndarray,
    lut: np.ndarray,
    amount: float = 1.0,
) -> np.ndarray:
    """Apply a 3D sRGB LUT using trilinear interpolation and linear lerp mixing.

    `lut` is indexed as `lut[r_idx, g_idx, b_idx, :]` over domain `[0.0, 1.0]`.
    """
    if not (0.0 <= amount <= 1.0):
        raise ValueError(f"amount must be in [0.0, 1.0], got {amount}")

    src = normalize_srgb_image(image)
    table = validate_lut_array(lut)
    if amount == 0.0:
        return src.copy()

    n = table.shape[0]
    coords = np.clip(src.astype(np.float64), 0.0, 1.0) * float(n - 1)

    r_coord = coords[..., 0]
    g_coord = coords[..., 1]
    b_coord = coords[..., 2]

    r0 = np.clip(np.floor(r_coord).astype(np.intp), 0, n - 2)
    g0 = np.clip(np.floor(g_coord).astype(np.intp), 0, n - 2)
    b0 = np.clip(np.floor(b_coord).astype(np.intp), 0, n - 2)

    r1 = r0 + 1
    g1 = g0 + 1
    b1 = b0 + 1

    fr = (r_coord - r0)[..., np.newaxis]
    fg = (g_coord - g0)[..., np.newaxis]
    fb = (b_coord - b0)[..., np.newaxis]

    # Interpolate along R axis
    c00 = table[r0, g0, b0] * (1.0 - fr) + table[r1, g0, b0] * fr
    c10 = table[r0, g1, b0] * (1.0 - fr) + table[r1, g1, b0] * fr
    c01 = table[r0, g0, b1] * (1.0 - fr) + table[r1, g0, b1] * fr
    c11 = table[r0, g1, b1] * (1.0 - fr) + table[r1, g1, b1] * fr

    # Interpolate along G axis
    c0 = c00 * (1.0 - fg) + c10 * fg
    c1 = c01 * (1.0 - fg) + c11 * fg

    # Interpolate along B axis
    lut_out = c0 * (1.0 - fb) + c1 * fb

    blended = (1.0 - float(amount)) * src + float(amount) * lut_out
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def apply_sharpen(image: np.ndarray, amount: float = 0.10) -> np.ndarray:
    """Apply clean-room 5-tap spatial sharpening filter in [0, 1] sRGB space."""
    if not (0.0 <= amount <= 1.0):
        raise ValueError(f"sharpen amount must be in [0.0, 1.0], got {amount}")

    src = normalize_srgb_image(image)
    if src.ndim != 3:
        raise ValueError(f"Expected 3D HxWx3 image for spatial sharpen, got {src.shape}")
    if amount == 0.0:
        return src.copy()

    padded = np.pad(src.astype(np.float64), ((1, 1), (1, 1), (0, 0)), mode="edge")
    center = padded[1:-1, 1:-1]
    neighbors = (
        padded[:-2, 1:-1]  # up
        + padded[2:, 1:-1]  # down
        + padded[1:-1, :-2]  # left
        + padded[1:-1, 2:]  # right
    )
    sharpened = center + float(amount) * (4.0 * center - neighbors)
    return np.clip(sharpened, 0.0, 1.0).astype(np.float32)


def apply_obs_pipeline(
    image: np.ndarray,
    lut: np.ndarray,
    obs_settings: OBSFilterSettings | None = None,
    *,
    return_uint8: bool = False,
) -> np.ndarray:
    """Apply OBS-equivalent filter chain: 3D LUT first, followed by Sharpen."""
    settings = obs_settings or OBSFilterSettings()
    after_lut = apply_lut_trilinear(image, lut, amount=settings.lut_amount)
    after_sharpen = apply_sharpen(after_lut, amount=settings.sharpen)
    if return_uint8:
        return np.clip(np.rint(after_sharpen * 255.0), 0.0, 255.0).astype(np.uint8)
    return after_sharpen
