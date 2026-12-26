"""Unit tests for sRGB, Linear RGB, Oklab, and Rec.709 YCbCr color transforms."""

from __future__ import annotations

import numpy as np
import pytest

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


def test_srgb_linear_roundtrip_and_endpoints() -> None:
    """sRGB <-> Linear conversion preserves endpoints and piecewise accuracy."""
    grid = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    rgb = np.stack((grid, grid * 0.7, np.flip(grid)), axis=-1)

    lin = srgb_to_linear(rgb)
    recovered = linear_to_srgb(lin)
    np.testing.assert_allclose(recovered, rgb, atol=1e-7)

    endpoints = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(srgb_to_linear(endpoints), endpoints, atol=1e-6)


def test_oklab_roundtrip_and_d65_achromatic_axis() -> None:
    """Oklab preserves neutral greys at (a=0, b=0) and white at (L=1, a=0, b=0)."""
    greys = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    lab_greys = srgb_to_oklab(greys)
    np.testing.assert_allclose(lab_greys[:, 1:], 0.0, atol=1e-6)
    np.testing.assert_allclose(lab_greys[-1], [1.0, 0.0, 0.0], atol=1e-6)

    rng = np.random.default_rng(42)
    samples = rng.uniform(0.05, 0.95, size=(128, 3)).astype(np.float64)
    lab = linear_rgb_to_oklab(samples)
    back = oklab_to_linear_rgb(lab)
    np.testing.assert_allclose(back, samples, atol=1e-7)

    srgb_back = oklab_to_srgb(srgb_to_oklab(samples))
    np.testing.assert_allclose(srgb_back, samples, atol=1e-6)


def test_oklab_delta_e_symmetry_and_zero_identity() -> None:
    """Oklab delta E is zero for identical colors and symmetric."""
    a = np.array([[0.5, 0.02, -0.01]], dtype=np.float32)
    b = np.array([[0.6, -0.02, 0.03]], dtype=np.float32)
    assert float(oklab_delta_e(a, a)[0]) == pytest.approx(0.0, abs=1e-7)
    assert float(oklab_delta_e(a, b)[0]) == pytest.approx(float(oklab_delta_e(b, a)[0]))


def test_ycbcr_bt709_neutrals_and_skin_tone_angle() -> None:
    """BT.709 produces zero chroma for greys and ~123 deg for natural skin tones."""
    grey = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    ycc = srgb_to_ycbcr_bt709(grey)
    np.testing.assert_allclose(ycc[0], [0.5, 0.0, 0.0], atol=1e-6)

    # Representative natural skin tones in sRGB should lie near the ~123 deg skin line.
    skin_samples = np.array(
        [
            [0.78, 0.56, 0.48],
            [0.74, 0.52, 0.42],
            [0.58, 0.39, 0.31],
        ],
        dtype=np.float32,
    )
    angles = skin_tone_angle_deg(skin_samples)
    assert np.all((angles >= 110.0) & (angles <= 140.0))
    assert abs(float(np.mean(angles)) - SKIN_TONE_TARGET_ANGLE_DEG) < 12.0


def test_spaces_reject_invalid_channel_dimension() -> None:
    """Transforms raise ValueError when trailing dimension != 3."""
    with pytest.raises(ValueError):
        srgb_to_linear(np.zeros((4, 4), dtype=np.float32))
