"""End-to-end simulation tests for Stage 1 UVC + Stage 2 LUT + simulate CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from max_cam.calibration import ProfileStore, run_simulation
from max_cam.cli import app
from max_cam.models import ColorRange, ColorStyle, UVCControlName

runner = CliRunner()


def test_run_simulation_converges_uvc_and_verifies_outputs(tmp_path: Path) -> None:
    """run_simulation converges Focus/WB/Exposure/Gain and writes verified .cube + PNG + JSON."""
    report = run_simulation(
        scene_name="cool_blue_tint",
        profile_name="sim_cool",
        style=ColorStyle.NEUTRAL,
        color_range=ColorRange.PARTIAL,
        output_dir=tmp_path,
    )

    s1 = report.stage1
    s2 = report.stage2

    # Focus converged tightly to scene optimal_focus (45)
    assert s1.focus_value is not None
    assert abs(s1.focus_value - 45) <= 5
    # Exposure & Gain kept skin luma healthy without heavy noise/clipping
    assert s1.skin_clipped < 0.01
    assert 0.48 <= s1.skin_luma <= 0.72
    # Auto modes disabled and digital controls set to defaults
    assert s1.applied_settings.controls[UVCControlName.AUTO_EXPOSURE].value == 0
    assert s1.applied_settings.controls[UVCControlName.BRIGHTNESS].value == 128

    # Exported artifacts exist and passed disk verification
    assert s2.lut_path.is_file()
    assert s2.lut_path.suffix == ".cube"
    assert s2.cube_report.passed
    assert s2.before_after_path.is_file()
    assert s2.profile_path.is_file()

    # ProfileStore loads saved profile cleanly
    loaded = ProfileStore(tmp_path / "profiles").load("sim_cool")
    assert loaded.lut_path == str(s2.lut_path)
    assert loaded.decode_settings.color_range is ColorRange.PARTIAL

    # Color metrics improved
    assert s2.optimization.after_white_delta_e <= s2.optimization.before_white_delta_e


def test_cli_simulate_command_runs_end_to_end(tmp_path: Path) -> None:
    """`max-cam simulate` executes cleanly and outputs before/after metrics and artifacts."""
    out_dir = tmp_path / "cli_sim"
    result = runner.invoke(
        app,
        [
            "simulate",
            "--scene",
            "washed_grey_veil",
            "--style",
            "warm_natural",
            "--color-range",
            "full",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "White-sheet Oklab Chroma dE" in result.stdout
    assert "Artifacts ->" in result.stdout
    assert any(out_dir.glob("*.cube"))
    assert any(out_dir.glob("*_before_after.png"))


def test_cli_simulate_rejects_unknown_scene(tmp_path: Path) -> None:
    """`max-cam simulate` exits with code 2 on unknown scenario name."""
    result = runner.invoke(
        app,
        ["simulate", "--scene", "unknown_scene", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 2


def test_stage1_dark_room_recovers_with_high_gain_and_restores_pre_wb_exposure() -> None:
    """In dim scenes, Stage 1 uses high Gain rather than getting stuck at dark exposure."""
    from max_cam.calibration.pipeline import run_stage1_uvc_calibration
    from max_cam.capture import MockFrameProvider, SyntheticSceneProfile, SyntheticStage
    from max_cam.uvc import MockUVCController

    dim_scene = SyntheticSceneProfile(
        name="dim_room",
        optimal_focus=25,
        ambient_wb_kelvin=3800.0,
        optimal_exposure=-3.5,
        base_noise_std=0.005,
    )
    with (
        MockUVCController(default_settle_ms=0) as ctrl,
        MockFrameProvider(ctrl, scene=dim_scene) as frames,
    ):
        def _sw(k: str) -> None:
            frames.stage = (
                SyntheticStage.WHITE_SHEET
                if k == "white_sheet"
                else SyntheticStage.NORMAL
            )

        res = run_stage1_uvc_calibration(ctrl, frames, on_stage_switch=_sw, flush_count=2)
        assert res.focus_value is not None and abs(res.focus_value - 25) <= 10
        assert res.gain_value is not None and res.gain_value >= 60
        assert res.skin_luma >= 0.42
