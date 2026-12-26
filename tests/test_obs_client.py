"""Tests for isolated obs-websocket v5 filter deployer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from max_cam.color import identity_lut, write_cube
from max_cam.exceptions import OBSIntegrationError
from max_cam.models import OBSFilterSettings, ProfileConfig, UVCSettings
from max_cam.obs import (
    LUT_FILTER_KIND,
    LUT_FILTER_NAME,
    SHARPEN_FILTER_KIND,
    SHARPEN_FILTER_NAME,
    OBSFilterDeployer,
)


class _FakeReqClient:
    def __init__(self, initial_filters: list[dict[str, Any]] | None = None) -> None:
        self.filters = list(initial_filters or [])
        self.created: list[tuple[str, str, str, dict[str, Any]]] = []
        self.updated: list[tuple[str, str, dict[str, Any], bool | None]] = []
        self.enabled_calls: list[tuple[str, str, bool]] = []
        self.disconnected = False

    def get_source_filter_list(self, name: str) -> SimpleNamespace:
        _ = name
        return SimpleNamespace(filters=self.filters)

    def create_source_filter(
        self,
        source_name: str,
        filter_name: str,
        filter_kind: str,
        filter_settings: dict[str, Any] | None = None,
    ) -> None:
        self.created.append((source_name, filter_name, filter_kind, filter_settings or {}))

    def set_source_filter_settings(
        self,
        source_name: str,
        filter_name: str,
        settings: dict[str, Any],
        overlay: bool | None = None,
    ) -> None:
        self.updated.append((source_name, filter_name, settings, overlay))

    def set_source_filter_enabled(
        self,
        source_name: str,
        filter_name: str,
        enabled: bool,
    ) -> None:
        self.enabled_calls.append((source_name, filter_name, enabled))

    def disconnect(self) -> None:
        self.disconnected = True


def test_obs_deployer_creates_and_updates_filters_and_warns_on_stacked_color(
    tmp_path: Path,
) -> None:
    """OBSFilterDeployer creates missing filters, updates existing ones, and warns on stacking."""
    lut_path = tmp_path / "dia_20261226_191500.cube"
    write_cube(lut_path, identity_lut(5), verify=False)
    profile = ProfileConfig(
        name="dia",
        device_id="c920",
        device_name="HD Pro Webcam C920",
        uvc_settings=UVCSettings(),
        lut_path=str(lut_path),
        obs_filter_settings=OBSFilterSettings(lut_amount=1.0, sharpen=0.11),
    )

    # First run: neither filter exists -> both created
    client_create = _FakeReqClient(
        initial_filters=[
            {"filterName": "Old Color Correction", "filterKind": "color_filter_v2"},
        ]
    )
    deployer1 = OBSFilterDeployer(client_factory=lambda **_: client_create)
    rep1 = deployer1.deploy_profile(profile, source_name="Webcam C920")

    assert rep1.lut_action == "created"
    assert rep1.sharpen_action == "created"
    assert rep1.lut_path == lut_path.resolve()
    assert len(rep1.warnings) == 1
    assert "Old Color Correction" in rep1.warnings[0]
    assert client_create.disconnected
    assert client_create.created[0][:3] == ("Webcam C920", LUT_FILTER_NAME, LUT_FILTER_KIND)
    assert client_create.created[0][3]["image_path"] == str(lut_path.resolve())
    assert client_create.created[1][:3] == (
        "Webcam C920",
        SHARPEN_FILTER_NAME,
        SHARPEN_FILTER_KIND,
    )
    assert client_create.created[1][3]["sharpness"] == pytest.approx(0.11)

    # Second run: both filters already exist -> both updated idempotently
    client_update = _FakeReqClient(
        initial_filters=[
            {"filterName": LUT_FILTER_NAME, "filterKind": LUT_FILTER_KIND},
            {"filterName": SHARPEN_FILTER_NAME, "filterKind": SHARPEN_FILTER_KIND},
        ]
    )
    deployer2 = OBSFilterDeployer(client_factory=lambda **_: client_update)
    rep2 = deployer2.deploy_profile(profile, source_name="Webcam C920")

    assert rep2.lut_action == "updated"
    assert rep2.sharpen_action == "updated"
    assert rep2.warnings == ()
    assert len(client_update.updated) == 2
    assert len(client_update.enabled_calls) == 2


def test_obs_deployer_errors_on_missing_lut_and_unreachable_obs(tmp_path: Path) -> None:
    """OBSFilterDeployer raises OBSIntegrationError on missing LUT or connection errors."""
    missing_profile = ProfileConfig(
        name="no_lut",
        device_id="c920",
        device_name="C920",
        uvc_settings=UVCSettings(),
        lut_path=str(tmp_path / "missing.cube"),
    )
    deployer = OBSFilterDeployer(client_factory=lambda **_: _FakeReqClient())
    with pytest.raises(OBSIntegrationError):
        deployer.deploy_profile(missing_profile, source_name="Webcam")

    valid_lut = tmp_path / "ok.cube"
    write_cube(valid_lut, identity_lut(5), verify=False)
    ok_profile = missing_profile.model_copy(update={"lut_path": str(valid_lut)})

    def _fail_connect(**_: Any) -> Any:
        raise ConnectionRefusedError("OBS WebSocket closed")

    unreachable = OBSFilterDeployer(client_factory=_fail_connect)
    with pytest.raises(OBSIntegrationError):
        unreachable.deploy_profile(ok_profile, source_name="Webcam")
