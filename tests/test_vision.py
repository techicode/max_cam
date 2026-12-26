"""Tests for vision metrics: white-sheet anti-clipping, focus, noise, motion blur, skin."""

from __future__ import annotations

import numpy as np
import pytest

from max_cam.capture import (
    DEFAULT_SYNTHETIC_SCENES,
    MockFrameProvider,
    SyntheticStage,
)
from max_cam.models import UVCControlName
from max_cam.uvc import MockUVCController
from max_cam.vision import (
    detect_face_roi,
    evaluate_skin_tone_ycbcr,
    evaluate_white_sheet_roi,
    laplacian_sharpness,
    motion_blur_score,
    skin_clipping_and_luma,
    temporal_noise_std,
)


def test_white_sheet_anti_clipping_and_linear_zone() -> None:
    """evaluate_white_sheet_roi detects linear zone (140-210), clipping >=245, and underexposure."""
    linear_sheet = np.full((120, 160, 3), 175, dtype=np.uint8)
    ok_rep = evaluate_white_sheet_roi(linear_sheet)
    assert ok_rep.in_linear_zone
    assert ok_rep.status == "ok"
    assert ok_rep.clipped_fraction == 0.0

    # Clipping >= 245 on > 1% of ROI
    clipped_sheet = linear_sheet.copy()
    clipped_sheet[40:60, 60:80] = 250
    clip_rep = evaluate_white_sheet_roi(clipped_sheet)
    assert not clip_rep.in_linear_zone
    assert clip_rep.status == "overexposed"
    assert clip_rep.clipped_fraction >= 0.01

    # Subexposed (< 140)
    dark_sheet = np.full((120, 160, 3), 95, dtype=np.uint8)
    dark_rep = evaluate_white_sheet_roi(dark_sheet)
    assert not dark_rep.in_linear_zone
    assert dark_rep.status == "underexposed"


def test_vision_metrics_on_synthetic_camera_controls() -> None:
    """Sharpness peaks at optimal focus; noise and motion blur respond to Gain/Exposure."""
    scene = DEFAULT_SYNTHETIC_SCENES["cool_blue_tint"]
    with (
        MockUVCController(default_settle_ms=0) as ctrl,
        MockFrameProvider(ctrl, scene=scene) as frames,
    ):
        ctrl.reset_to_clean_manual()
        ctrl.set_control(UVCControlName.WHITE_BALANCE, 5200)
        ctrl.set_control(UVCControlName.EXPOSURE, -6)

        # Focus peak
        ctrl.set_control(UVCControlName.FOCUS, scene.optimal_focus)
        sharp_frame = frames.read_frame().rgb
        roi = detect_face_roi(sharp_frame)
        sharp_score = laplacian_sharpness(sharp_frame, roi=roi)

        ctrl.set_control(UVCControlName.FOCUS, 200)
        blur_frame = frames.read_frame().rgb
        blur_score = laplacian_sharpness(blur_frame, roi=roi)
        assert sharp_score > blur_score * 1.5

        # Temporal noise increases with UVC Gain
        ctrl.set_control(UVCControlName.FOCUS, scene.optimal_focus)
        ctrl.set_control(UVCControlName.GAIN, 0)
        low_gain_seq = [frames.read_frame().rgb for _ in range(4)]
        ctrl.set_control(UVCControlName.GAIN, 180)
        high_gain_seq = [frames.read_frame().rgb for _ in range(4)]
        assert temporal_noise_std(high_gain_seq) > temporal_noise_std(low_gain_seq) * 2.0

        # Motion blur score rises when exposure is pushed slower (-3)
        ctrl.set_control(UVCControlName.GAIN, 0)
        ctrl.set_control(UVCControlName.EXPOSURE, -3)
        motion_frame = frames.read_frame().rgb
        assert motion_blur_score(motion_frame, roi=roi, sharp_reference=sharp_score) > 0.25


def test_skin_luma_clipping_and_ycbcr_angle() -> None:
    """Skin metrics detect natural skin angle near 123 deg and highlight clipping on close-up."""
    scene = DEFAULT_SYNTHETIC_SCENES["cool_blue_tint"]
    with (
        MockUVCController(default_settle_ms=0) as ctrl,
        MockFrameProvider(ctrl, scene=scene) as frames,
    ):
        ctrl.reset_to_clean_manual()
        ctrl.set_control(UVCControlName.FOCUS, scene.optimal_focus)
        ctrl.set_control(UVCControlName.WHITE_BALANCE, 5600)
        ctrl.set_control(UVCControlName.EXPOSURE, -6)

        frames.stage = SyntheticStage.NORMAL
        normal = frames.read_averaged_frames(4)
        luma, clipped = skin_clipping_and_luma(normal)
        angle, err = evaluate_skin_tone_ycbcr(normal)
        assert 0.35 <= luma <= 0.80
        assert clipped < 0.01
        assert err < 20.0
        assert 100.0 <= angle <= 150.0

        # Overexposed close-up triggers clipping
        frames.stage = SyntheticStage.CLOSE_UP
        ctrl.set_control(UVCControlName.EXPOSURE, -3)
        hot_closeup = frames.read_frame().rgb
        _, hot_clipped = skin_clipping_and_luma(hot_closeup)
        assert hot_clipped > 0.01

    with pytest.raises(ValueError):
        temporal_noise_std([np.zeros((10, 10, 3), dtype=np.uint8)])


def test_face_roi_ignores_bright_red_orange_shirt_and_centers_portrait() -> None:
    """detect_face_roi and analyze_framing isolate the face without merging red/orange shirts."""
    import cv2

    from max_cam.gui import analyze_framing

    img = np.full((360, 640, 3), 30, dtype=np.uint8)
    # Bright red/orange shirt spanning bottom third (y=220..360)
    cv2.ellipse(img, (320, 330), (150, 110), 0, 0, 360, (220, 58, 28), -1)
    # Centered face around upper-middle rule-of-thirds (y=95..215)
    cv2.ellipse(img, (320, 155), (48, 62), 0, 0, 360, (194, 143, 117), -1)

    roi = detect_face_roi(img)
    assert roi.detected
    # Face ROI bottom must stay near chin (~215-245), NOT swallow shirt down to y=360
    assert roi.y + roi.h < 260
    framing = analyze_framing(img)
    assert framing.centered
