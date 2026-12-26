"""Isolated optional obs-websocket v5 integration."""

from __future__ import annotations

from max_cam.obs.client import (
    LUT_FILTER_KIND,
    LUT_FILTER_NAME,
    SHARPEN_FILTER_KIND,
    SHARPEN_FILTER_NAME,
    OBSDeployReport,
    OBSFilterDeployer,
    deploy_profile_to_obs,
)

__all__ = [
    "LUT_FILTER_KIND",
    "LUT_FILTER_NAME",
    "OBSDeployReport",
    "OBSFilterDeployer",
    "SHARPEN_FILTER_KIND",
    "SHARPEN_FILTER_NAME",
    "deploy_profile_to_obs",
]
