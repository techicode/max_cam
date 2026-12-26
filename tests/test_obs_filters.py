"""Tests for clean-room OBS parity filters and reference trilinear parity."""

from __future__ import annotations

import numpy as np
import pytest

from max_cam.color.obs_filters import (
    apply_lut_trilinear,
    apply_obs_pipeline,
    apply_sharpen,
)
from max_cam.models import OBSFilterSettings


def _make_identity_lut(size: int = 17) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack((r, g, b), axis=-1)


def _reference_trilinear_pixel(rgb: tuple[float, float, float], lut: np.ndarray) -> np.ndarray:
    """Independent scalar reference trilinear evaluator for parity verification."""
    n = lut.shape[0]
    rx = min(max(rgb[0], 0.0), 1.0) * (n - 1)
    gx = min(max(rgb[1], 0.0), 1.0) * (n - 1)
    bx = min(max(rgb[2], 0.0), 1.0) * (n - 1)

    r0 = min(int(np.floor(rx)), n - 2)
    g0 = min(int(np.floor(gx)), n - 2)
    b0 = min(int(np.floor(bx)), n - 2)

    fr = rx - r0
    fg = gx - g0
    fb = bx - b0

    out = np.zeros(3, dtype=np.float64)
    for dr in (0, 1):
        wr = fr if dr else (1.0 - fr)
        for dg in (0, 1):
            wg = fg if dg else (1.0 - fg)
            for db in (0, 1):
                wb = fb if db else (1.0 - fb)
                out += (wr * wg * wb) * lut[r0 + dr, g0 + dg, b0 + db]
    return out


def test_identity_lut_and_lerp_amount_blending() -> None:
    """Identity LUT preserves colors; amount=0.5 blends halfway to LUT output."""
    rng = np.random.default_rng(7)
    img = rng.uniform(0.0, 1.0, size=(8, 8, 3)).astype(np.float32)
    id_lut = _make_identity_lut(33)

    out_id = apply_lut_trilinear(img, id_lut, amount=1.0)
    np.testing.assert_allclose(out_id, img, atol=1e-6)

    # Non-linear warm LUT: boost red, reduce blue slightly
    warm_lut = id_lut.copy()
    warm_lut[..., 0] = np.clip(warm_lut[..., 0] * 1.1 + 0.02, 0.0, 1.0)
    warm_lut[..., 2] = np.clip(warm_lut[..., 2] * 0.85, 0.0, 1.0)

    out_full = apply_lut_trilinear(img, warm_lut, amount=1.0)
    out_zero = apply_lut_trilinear(img, warm_lut, amount=0.0)
    out_half = apply_lut_trilinear(img, warm_lut, amount=0.5)

    np.testing.assert_allclose(out_zero, img, atol=1e-6)
    np.testing.assert_allclose(out_half, 0.5 * img + 0.5 * out_full, atol=1e-6)


def test_trilinear_parity_against_scalar_reference() -> None:
    """Vectorized apply_lut_trilinear matches independent scalar reference to float32 precision."""
    rng = np.random.default_rng(123)
    lut = _make_identity_lut(17)
    # Apply smooth non-trivial warping across all 3 channels
    lut[..., 0] = np.clip(0.04 + 0.90 * (lut[..., 0] ** 0.92), 0.0, 1.0)
    lut[..., 1] = np.clip(0.95 * lut[..., 1] + 0.03 * lut[..., 0], 0.0, 1.0)
    lut[..., 2] = np.clip(0.88 * (lut[..., 2] ** 1.08), 0.0, 1.0)

    samples = rng.uniform(0.0, 1.0, size=(10, 10, 3)).astype(np.float32)
    # Include exact 0.0 and 1.0 corners
    samples[0, 0] = [0.0, 0.0, 0.0]
    samples[0, 1] = [1.0, 1.0, 1.0]
    samples[0, 2] = [1.0, 0.0, 0.5]

    vec_out = apply_lut_trilinear(samples, lut, amount=1.0)
    for y in range(samples.shape[0]):
        for x in range(samples.shape[1]):
            ref = _reference_trilinear_pixel(tuple(map(float, samples[y, x])), lut)
            np.testing.assert_allclose(vec_out[y, x], ref, atol=1e-5)


def test_sharpen_and_obs_pipeline_ordering() -> None:
    """Sharpen preserves flat images, enhances edges, and runs strictly after the LUT."""
    flat = np.full((6, 6, 3), 0.4, dtype=np.float32)
    np.testing.assert_allclose(apply_sharpen(flat, amount=0.12), flat, atol=1e-6)

    # Step edge image
    edge = np.full((8, 8, 3), 0.3, dtype=np.float32)
    edge[:, 4:] = 0.6
    sharp = apply_sharpen(edge, amount=0.10)
    assert sharp[3, 4, 0] > edge[3, 4, 0]
    assert sharp[3, 3, 0] < edge[3, 3, 0]

    # Non-linear LUT where LUT->Sharpen differs from Sharpen->LUT
    lut = _make_identity_lut(17)
    lut = np.clip(lut**1.8, 0.0, 1.0)
    settings = OBSFilterSettings(lut_amount=1.0, sharpen=0.10)

    chained = apply_obs_pipeline(edge, lut, settings)
    expected = apply_sharpen(apply_lut_trilinear(edge, lut, amount=1.0), amount=0.10)
    reversed_order = apply_lut_trilinear(apply_sharpen(edge, amount=0.10), lut, amount=1.0)

    np.testing.assert_allclose(chained, expected, atol=1e-6)
    assert not np.allclose(chained, reversed_order, atol=1e-4)

    uint8_out = apply_obs_pipeline((edge * 255).astype(np.uint8), lut, settings, return_uint8=True)
    assert uint8_out.dtype == np.uint8
    assert uint8_out.shape == edge.shape


def test_obs_filters_input_validation() -> None:
    """Invalid LUT shapes, NaNs, or out-of-range amounts raise ValueError."""
    img = np.zeros((4, 4, 3), dtype=np.float32)
    id_lut = _make_identity_lut(5)

    with pytest.raises(ValueError):
        apply_lut_trilinear(img, id_lut, amount=1.5)

    bad_lut = id_lut.copy()
    bad_lut[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        apply_lut_trilinear(img, bad_lut)

    with pytest.raises(ValueError):
        apply_sharpen(img, amount=-0.1)
