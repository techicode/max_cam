"""Tests for Adobe .cube 1.0 (33x33x33) I/O, ordering, and post-export verification."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from max_cam.color import (
    CUBE_DEFAULT_SIZE,
    apply_lut_trilinear,
    identity_lut,
    read_cube,
    verify_cube_file,
    versioned_lut_filename,
    write_cube,
)
from max_cam.exceptions import CalibrationError


def test_versioned_lut_filename_format() -> None:
    """Versioned .cube filenames include sanitized profile name and timestamp."""
    ts = datetime(2026, 12, 26, 18, 30, 5, tzinfo=UTC)
    assert versioned_lut_filename("dia_oficina", ts) == "dia_oficina_20261226_183005.cube"
    assert versioned_lut_filename("my/profile!", ts) == "my_profile_20261226_183005.cube"


def test_cube_write_read_roundtrip_and_axis_ordering(tmp_path: Path) -> None:
    """write_cube/read_cube preserves R-fastest ordering and passes verification."""
    lut = identity_lut(CUBE_DEFAULT_SIZE)
    # Apply distinct monotonic channel curves so R/G/B axis swaps would fail immediately
    lut[..., 0] = np.clip(0.92 * (lut[..., 0] ** 0.90) + 0.02, 0.0, 1.0)
    lut[..., 1] = np.clip(0.95 * lut[..., 1], 0.0, 1.0)
    lut[..., 2] = np.clip(0.85 * (lut[..., 2] ** 1.15), 0.0, 1.0)

    cube_path = tmp_path / versioned_lut_filename("dia")
    report = write_cube(cube_path, lut, verify=True)
    assert report is not None
    assert report.passed
    assert report.size == CUBE_DEFAULT_SIZE
    assert report.is_monotonic_r and report.is_monotonic_g and report.is_monotonic_b
    assert report.corners_ok

    reloaded = read_cube(cube_path)
    assert reloaded.shape == (33, 33, 33, 3)
    np.testing.assert_allclose(reloaded, lut, atol=1e-5)

    # Trilinear evaluation on reloaded LUT matches original LUT output
    probe = np.array([[0.8, 0.3, 0.1], [0.2, 0.7, 0.9]], dtype=np.float32)
    np.testing.assert_allclose(
        apply_lut_trilinear(probe, reloaded),
        apply_lut_trilinear(probe, lut),
        atol=1e-5,
    )


def test_verify_cube_file_rejects_out_of_bounds_inverted_and_nan(tmp_path: Path) -> None:
    """verify_cube_file rejects non-monotonic axes, out-of-[0,1] values, NaNs, and bad corners."""
    # Out-of-bounds LUT (> 1.0)
    oob_lut = identity_lut(5)
    oob_lut[4, 4, 4, 0] = 1.25
    oob_path = tmp_path / "oob.cube"
    write_cube(oob_path, oob_lut, verify=False)
    with pytest.raises(CalibrationError):
        verify_cube_file(oob_path, expected_size=5)

    # Non-monotonic (inverted) G axis
    inv_lut = identity_lut(5)
    inv_lut[:, 2, :, 1], inv_lut[:, 3, :, 1] = (
        inv_lut[:, 3, :, 1].copy(),
        inv_lut[:, 2, :, 1].copy(),
    )
    inv_path = tmp_path / "inverted.cube"
    write_cube(inv_path, inv_lut, verify=False)
    with pytest.raises(CalibrationError):
        verify_cube_file(inv_path, expected_size=5)

    # Corrupted corner (black brighter than white)
    bad_corner_lut = np.full((5, 5, 5, 3), 0.5, dtype=np.float32)
    bad_path = tmp_path / "flat_corners.cube"
    write_cube(bad_path, bad_corner_lut, verify=False)
    with pytest.raises(CalibrationError):
        verify_cube_file(bad_path, expected_size=5)

    # Explicit NaN line on disk
    nan_path = tmp_path / "nan.cube"
    valid_text = (tmp_path / "oob.cube").read_text(encoding="utf-8")
    nan_path.write_text(valid_text.replace("1.250000", "NaN"), encoding="utf-8")
    with pytest.raises(CalibrationError):
        read_cube(nan_path)
