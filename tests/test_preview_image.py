"""Tests for side-by-side before_after.png comparison rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from max_cam.color import render_before_after, save_before_after_png


def test_render_and_save_before_after_png(tmp_path: Path) -> None:
    """save_before_after_png writes a valid side-by-side PNG with header and divider."""
    before = np.full((64, 96, 3), 90, dtype=np.uint8)
    after = np.full((64, 96, 3), 0.65, dtype=np.float32)

    out_path = save_before_after_png(tmp_path / "nested" / "before_after.png", before, after)
    assert out_path.is_file()

    with Image.open(out_path) as img:
        assert img.format == "PNG"
        assert img.size == (96 * 2 + 4, 64 + 28)

    canvas = render_before_after(before, after)
    arr = np.asarray(canvas)
    # Left half bottom pixel matches `before` (~90), right half matches `after` (~166)
    assert abs(int(arr[40, 20, 0]) - 90) <= 1
    assert abs(int(arr[40, 96 + 4 + 20, 0]) - 166) <= 1


def test_render_before_after_rejects_mismatched_shapes() -> None:
    """render_before_after raises ValueError when image shapes differ."""
    with pytest.raises(ValueError):
        render_before_after(
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.zeros((32, 48, 3), dtype=np.uint8),
        )
