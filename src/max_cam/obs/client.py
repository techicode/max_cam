"""Isolated obs-websocket v5 client for deploying LUT and Sharpen filters to OBS."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from max_cam.exceptions import OBSIntegrationError
from max_cam.models import ProfileConfig

LUT_FILTER_NAME = "AutoCamCal LUT"
LUT_FILTER_KIND = "clut_filter"
SHARPEN_FILTER_NAME = "AutoCamCal Sharpen"
SHARPEN_FILTER_KIND = "sharpness_filter"

_STACKED_COLOR_FILTER_KINDS = frozenset(
    {
        "clut_filter",
        "color_filter",
        "color_filter_v2",
        "color_grade_filter",
    }
)


@dataclass(frozen=True, slots=True)
class OBSDeployReport:
    """Summary of filters created or updated in OBS Studio."""

    source_name: str
    lut_path: Path
    lut_action: str
    sharpen_action: str
    warnings: tuple[str, ...]


def _default_client_factory(
    *,
    host: str,
    port: int,
    password: str,
    timeout: float,
) -> Any:
    try:
        import obsws_python as obs
    except ImportError as exc:
        raise OBSIntegrationError(
            "obsws-python is not installed; install optional extra with `uv sync --extra obs`."
        ) from exc
    return obs.ReqClient(host=host, port=port, password=password, timeout=timeout)


class OBSFilterDeployer:
    """Manages idempotent deployment of `clut_filter` and `sharpness_filter` via OBS WS v5."""

    def __init__(
        self,
        *,
        host: str = "localhost",
        port: int = 4455,
        password: str | None = None,
        timeout: float = 5.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._password = (
            password if password is not None else os.environ.get("OBS_WEBSOCKET_PASSWORD", "")
        )
        self._timeout = timeout
        self._client_factory = client_factory or _default_client_factory

    def deploy_profile(self, profile: ProfileConfig, source_name: str) -> OBSDeployReport:
        """Create or update AutoCamCal LUT + Sharpen filters on an OBS video source."""
        if not profile.lut_path:
            raise OBSIntegrationError(
                f"Profile {profile.name!r} has no lut_path configured; run `calibrate` first."
            )
        lut_abs = Path(profile.lut_path).expanduser().resolve()
        if not lut_abs.is_file():
            raise OBSIntegrationError(f"LUT file not found on disk: {lut_abs}")

        try:
            client = self._client_factory(
                host=self._host,
                port=self._port,
                password=self._password,
                timeout=self._timeout,
            )
        except OBSIntegrationError:
            raise
        except Exception as exc:
            raise OBSIntegrationError(
                f"Could not connect to obs-websocket at {self._host}:{self._port} "
                f"(is OBS open with WebSocket Server enabled?): {exc}"
            ) from exc

        try:
            return self._apply_filters(client, profile, source_name, lut_abs)
        finally:
            disconnect = getattr(client, "disconnect", None)
            if callable(disconnect):
                disconnect()

    def _apply_filters(
        self,
        client: Any,
        profile: ProfileConfig,
        source_name: str,
        lut_abs: Path,
    ) -> OBSDeployReport:
        try:
            resp = client.get_source_filter_list(source_name)
        except Exception as exc:
            raise OBSIntegrationError(
                f"Failed querying filters for OBS source {source_name!r}: {exc}"
            ) from exc

        existing = {
            f["filterName"]: f
            for f in getattr(resp, "filters", [])
            if isinstance(f, dict) and "filterName" in f
        }

        warnings: list[str] = []
        for fname, fmeta in existing.items():
            fkind = fmeta.get("filterKind", "")
            if fkind in _STACKED_COLOR_FILTER_KINDS and fname != LUT_FILTER_NAME:
                warnings.append(
                    f"Existing color filter {fname!r} ({fkind}) on {source_name!r} may double-"
                    "process color; disable/remove it to preserve single-LUT OBS parity."
                )

        lut_settings = {
            "image_path": str(lut_abs),
            "clut_amount": float(profile.obs_filter_settings.lut_amount),
        }
        sharpen_settings = {
            "sharpness": float(profile.obs_filter_settings.sharpen),
        }

        lut_action = self._upsert_filter(
            client,
            source_name=source_name,
            filter_name=LUT_FILTER_NAME,
            filter_kind=LUT_FILTER_KIND,
            settings=lut_settings,
            existing=existing,
        )
        sharpen_action = self._upsert_filter(
            client,
            source_name=source_name,
            filter_name=SHARPEN_FILTER_NAME,
            filter_kind=SHARPEN_FILTER_KIND,
            settings=sharpen_settings,
            existing=existing,
        )

        return OBSDeployReport(
            source_name=source_name,
            lut_path=lut_abs,
            lut_action=lut_action,
            sharpen_action=sharpen_action,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _upsert_filter(
        client: Any,
        *,
        source_name: str,
        filter_name: str,
        filter_kind: str,
        settings: dict[str, Any],
        existing: dict[str, dict[str, Any]],
    ) -> str:
        try:
            if filter_name in existing:
                client.set_source_filter_settings(source_name, filter_name, settings, overlay=True)
                client.set_source_filter_enabled(source_name, filter_name, True)
                return "updated"
            client.create_source_filter(source_name, filter_name, filter_kind, settings)
            return "created"
        except Exception as exc:
            raise OBSIntegrationError(
                f"Failed deploying {filter_kind} ({filter_name!r}) on {source_name!r}: {exc}"
            ) from exc


def deploy_profile_to_obs(
    profile: ProfileConfig,
    *,
    source_name: str,
    host: str = "localhost",
    port: int = 4455,
    password: str | None = None,
) -> OBSDeployReport:
    """Convenience wrapper deploying a calibrated ProfileConfig to OBS via WebSocket v5."""
    deployer = OBSFilterDeployer(host=host, port=port, password=password)
    return deployer.deploy_profile(profile, source_name=source_name)
