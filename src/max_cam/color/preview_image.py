"""Side-by-side before/after visual comparison image generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from max_cam.color.obs_filters import normalize_srgb_image


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    norm = normalize_srgb_image(image)
    if norm.ndim != 3:
        raise ValueError(f"Expected 3D HxWx3 image, got shape {norm.shape}")
    return np.clip(np.rint(norm * 255.0), 0.0, 255.0).astype(np.uint8)


def render_before_after(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    *,
    left_label: str = "BEFORE (RAW)",
    right_label: str = "AFTER (LUT + SHARPEN)",
    divider_px: int = 4,
    header_px: int = 28,
) -> Image.Image:
    """Render a side-by-side Pillow comparison image with labels and center divider."""
    left = _to_uint8_rgb(before_rgb)
    right = _to_uint8_rgb(after_rgb)
    if left.shape != right.shape:
        raise ValueError(
            f"before_rgb shape {left.shape} does not match after_rgb shape {right.shape}"
        )

    h, w, _ = left.shape
    total_w = w * 2 + divider_px
    total_h = h + header_px

    canvas = Image.new("RGB", (total_w, total_h), color=(24, 24, 28))
    canvas.paste(Image.fromarray(left, mode="RGB"), (0, header_px))
    canvas.paste(Image.fromarray(right, mode="RGB"), (w + divider_px, header_px))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, 7), left_label, fill=(220, 220, 225))
    draw.text((w + divider_px + 10, 7), right_label, fill=(140, 235, 170))
    return canvas


def save_before_after_png(
    path: Path | str,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    *,
    left_label: str = "BEFORE (RAW)",
    right_label: str = "AFTER (LUT + SHARPEN)",
) -> Path:
    """Render and save `before_after.png` comparison image to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img = render_before_after(
        before_rgb,
        after_rgb,
        left_label=left_label,
        right_label=right_label,
    )
    img.save(target, format="PNG")
    return target
