"""Baseline package smoke tests."""

from __future__ import annotations

import importlib

import max_cam


def test_package_version_and_subpackages() -> None:
    """Verify package version and all core subpackages are importable."""
    assert max_cam.__version__ == "0.1.0"
    for subpkg in ("uvc", "capture", "vision", "color", "calibration", "obs", "cli"):
        mod = importlib.import_module(f"max_cam.{subpkg}")
        assert mod is not None
