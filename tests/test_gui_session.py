"""Headless tests for live logging, didactic overlays, and GuiCalibrationSession."""

from __future__ import annotations

import logging
from pathlib import Path

from max_cam.calibration import ProfileStore
from max_cam.gui import (
    CalibrationStep,
    GuiCalibrationSession,
    GuiSessionConfig,
    OverlayMode,
    analyze_framing,
    render_didactic_overlay,
)
from max_cam.logging_utils import configure_logging, shutdown_logging
from max_cam.models import ColorStyle, UVCControlName
from max_cam.vision import evaluate_white_sheet_roi


def test_configure_logging_writes_to_file_and_gui_sink(tmp_path: Path) -> None:
    """configure_logging flushes structured logs to disk and forwards lines to GUI sink."""
    sink_lines: list[str] = []
    log_path = tmp_path / "logs" / "live_test.log"

    try:
        active_path = configure_logging(
            enabled=True,
            log_file=log_path,
            gui_sink=sink_lines.append,
        )
        assert active_path == log_path
        log = logging.getLogger("max_cam.test")
        log.info("step=focus sharp=123.4")

        content = log_path.read_text(encoding="utf-8")
        assert "Live logging initialized" in content
        assert "step=focus sharp=123.4" in content
        assert any("step=focus sharp=123.4" in line for line in sink_lines)
    finally:
        shutdown_logging()


def test_gui_session_full_flow_saves_initial_and_final_captures(tmp_path: Path) -> None:
    """GuiCalibrationSession progresses through all steps and exports Initial vs Final artifacts."""
    cfg = GuiSessionConfig(
        profile_name="gui_dia",
        style=ColorStyle.WARM_NATURAL,
        demo_mode=True,
        demo_scene="cool_blue_tint",
        output_dir=tmp_path / "out",
        profiles_dir=tmp_path / "profiles",
        backups_dir=tmp_path / "backups",
    )
    session = GuiCalibrationSession(cfg)
    try:
        dev = session.start()
        assert "Demo" in dev.name
        assert session.step is CalibrationStep.FRAMING_BASELINE

        # Live sample in framing mode produces overlay and framing status
        live0 = session.read_live_sample()
        assert live0.framing is not None
        assert live0.display_rgb.shape == live0.raw_rgb.shape

        # Step 1: Initial Baseline capture
        baseline_path = session.capture_initial_baseline()
        assert baseline_path.is_file()
        assert session.step is CalibrationStep.STAGE1_FOCUS

        # Stage 1: Focus -> White Balance -> Exposure/Gain
        focus_val, _ = session.run_focus_step()
        assert focus_val is not None and abs(focus_val - 45) <= 5
        assert session.step is CalibrationStep.STAGE1_WHITE_BALANCE

        # Live sample during WB displays white-sheet traffic light
        live_wb = session.read_live_sample()
        assert live_wb.white_sheet is not None

        wb_val, _ = session.run_white_balance_step()
        assert wb_val is not None
        assert session.step is CalibrationStep.STAGE1_EXPOSURE_GAIN

        s1 = session.run_exposure_gain_step()
        assert s1.exposure_value is not None
        assert session.step is CalibrationStep.CAPTURE_A

        # Stage 2: 4 Guided captures A, B, C, D
        for key in ("A", "B", "C", "D"):
            session.capture_stage2_shot(key)
        assert session.step is CalibrationStep.OPTIMIZE_AND_FINAL

        # Finalize: LUT + verified .cube + final_result.png + initial_vs_final.png
        artifacts = session.finalize_and_capture_result()
        assert session.completed
        assert session.step is CalibrationStep.COMPLETE
        assert artifacts.initial_baseline_path.is_file()
        assert artifacts.final_result_path.is_file()
        assert artifacts.initial_vs_final_path.is_file()
        assert artifacts.stage2.lut_path.is_file()
        assert artifacts.stage2.cube_report.passed

        loaded = ProfileStore(cfg.profiles_dir).load("gui_dia")
        assert loaded.lut_path == str(artifacts.stage2.lut_path)

        # Live preview with LUT enabled works cleanly
        live_final = session.read_live_sample()
        assert live_final.display_rgb.shape == live_final.raw_rgb.shape

        # Overlays helper works directly in countdown & white_sheet modes
        framing = analyze_framing(live0.raw_rgb)
        ws = evaluate_white_sheet_roi(live0.raw_rgb)
        cd_img = render_didactic_overlay(
            live0.raw_rgb,
            mode=OverlayMode.COUNTDOWN,
            framing=framing,
            countdown_text="3",
            status_banner="Countdown",
        )
        ws_img = render_didactic_overlay(
            live0.raw_rgb,
            mode=OverlayMode.WHITE_SHEET,
            white_sheet=ws,
        )
        assert cd_img.shape == live0.raw_rgb.shape
        assert ws_img.shape == live0.raw_rgb.shape
    finally:
        session.cancel_and_restore()


def test_gui_session_cancel_midway_restores_initial_uvc(tmp_path: Path) -> None:
    """Cancelling GuiCalibrationSession before completion restores initial UVC controls."""
    cfg = GuiSessionConfig(
        profile_name="cancelled",
        demo_mode=True,
        output_dir=tmp_path / "out",
        profiles_dir=tmp_path / "profiles",
        backups_dir=tmp_path / "backups",
    )
    session = GuiCalibrationSession(cfg)
    session.start()
    session.capture_initial_baseline()
    session.run_focus_step()

    assert session.controller is not None
    # Verify UVC was mutated away from initial auto defaults
    assert not session.controller.get_control(UVCControlName.EXPOSURE).is_auto

    restored = session.cancel_and_restore()
    assert restored
    assert session.rolled_back
