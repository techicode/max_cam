"""Typed domain exceptions for AutoCamCal-OBS."""

from __future__ import annotations


class MaxCamError(Exception):
    """Base exception for all AutoCamCal-OBS errors."""


class CameraBusyError(MaxCamError):
    """Raised when the target video device is locked by another process (e.g. OBS)."""


class DeviceNotFoundError(MaxCamError):
    """Raised when the requested camera or UVC device cannot be found."""


class UVCControlError(MaxCamError):
    """Raised when querying or mutating a UVC hardware control fails."""


class ProfileError(MaxCamError):
    """Raised when loading, validating, or saving profiles/backups fails."""


class CalibrationError(MaxCamError):
    """Raised when physical or software calibration fails or violates invariants."""


class OBSIntegrationError(MaxCamError):
    """Raised when optional obs-websocket communication fails."""
