"""Live side-by-side preview comparing raw webcam signal vs. LUT + Sharpen (without OBS)."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from max_cam.capture.base import FrameProvider
from max_cam.color.obs_filters import apply_obs_pipeline
from max_cam.color.preview_image import render_before_after
from max_cam.models import OBSFilterSettings


def _default_cv2_display(window_name: str, bgr_frame: np.ndarray) -> int:
    cv2.imshow(window_name, bgr_frame)
    return int(cv2.waitKey(1) & 0xFF)


def run_live_preview(
    frames: FrameProvider,
    lut: np.ndarray,
    obs_settings: OBSFilterSettings | None = None,
    *,
    window_name: str = "AutoCamCal-OBS Preview (Q / Esc to quit)",
    max_frames: int | None = None,
    display_fn: Callable[[str, np.ndarray], int] | None = None,
) -> int:
    """Stream frames, apply clean-room OBS LUT+Sharpen pipeline, and display side-by-side."""
    settings = obs_settings or OBSFilterSettings()
    show = display_fn or _default_cv2_display
    using_cv2 = display_fn is None
    rendered_count = 0

    try:
        while max_frames is None or rendered_count < max_frames:
            captured = frames.read_frame()
            after_u8 = apply_obs_pipeline(captured.rgb, lut, settings, return_uint8=True)
            side_by_side_rgb = np.asarray(
                render_before_after(
                    captured.rgb,
                    after_u8,
                    left_label="RAW (PyAV Rec.709)",
                    right_label=f"OBS PREVIEW (LUT + Sharpen {settings.sharpen:.2f})",
                )
            )
            bgr = cv2.cvtColor(side_by_side_rgb, cv2.COLOR_RGB2BGR)
            rendered_count += 1
            key = show(window_name, bgr)
            if key in (ord("q"), ord("Q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if using_cv2:
            cv2.destroyAllWindows()

    return rendered_count
