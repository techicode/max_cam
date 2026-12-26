"""Atomic JSON persistence for calibration profiles and UVC rollback snapshots."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from pydantic import ValidationError

from max_cam.exceptions import ProfileError
from max_cam.models import ProfileConfig, UVCSnapshot
from max_cam.uvc.base import UVCController

_PROFILE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically using a same-directory temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ProfileError(f"Failed atomic write to {path}: {exc}") from exc


def _validate_profile_name(name: str) -> str:
    if not _PROFILE_NAME_RE.match(name):
        raise ProfileError(
            f"Invalid profile name {name!r}: must match ^[a-zA-Z0-9_-]{{1,64}}$"
        )
    return name


def _slugify_device_id(device_id: str) -> str:
    slug = _SAFE_SLUG_RE.sub("_", device_id).strip("_")
    return slug[:48] or "device"


class ProfileStore:
    """Manages lighting-scenario JSON profiles on disk."""

    def __init__(self, base_dir: Path | str = Path("profiles")) -> None:
        self._base_dir = Path(base_dir)

    @property
    def base_dir(self) -> Path:
        """Directory containing saved profile JSON files."""
        return self._base_dir

    def path_for(self, name: str) -> Path:
        """Return validated JSON file path for a profile name."""
        valid = _validate_profile_name(name)
        return self._base_dir / f"{valid}.json"

    def exists(self, name: str) -> bool:
        """Return True if a profile JSON exists on disk."""
        return self.path_for(name).is_file()

    def save(self, profile: ProfileConfig) -> Path:
        """Persist a ProfileConfig atomically to `<base_dir>/<name>.json`."""
        target = self.path_for(profile.name)
        atomic_write_text(target, profile.model_dump_json(indent=2) + "\n")
        return target

    def load(self, name: str) -> ProfileConfig:
        """Load and validate a ProfileConfig from disk."""
        target = self.path_for(name)
        if not target.is_file():
            raise ProfileError(f"Profile {name!r} not found at {target}")
        try:
            return ProfileConfig.model_validate_json(target.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ProfileError(f"Failed to load profile {name!r}: {exc}") from exc

    def list_profiles(self) -> list[str]:
        """Return sorted names of all saved profiles."""
        if not self._base_dir.exists():
            return []
        return sorted(p.stem for p in self._base_dir.glob("*.json") if p.is_file())

    def delete(self, name: str) -> None:
        """Delete a saved profile if it exists, or raise ProfileError."""
        target = self.path_for(name)
        if not target.is_file():
            raise ProfileError(f"Profile {name!r} not found at {target}")
        target.unlink()


class UVCBackupManager:
    """Persists timestamped UVC snapshots and resolves the latest backup for rollback."""

    LATEST_FILENAME = "latest.json"

    def __init__(self, base_dir: Path | str = Path("backups")) -> None:
        self._base_dir = Path(base_dir)

    @property
    def base_dir(self) -> Path:
        """Directory containing UVC backup JSON files."""
        return self._base_dir

    def save_snapshot(self, snapshot: UVCSnapshot) -> Path:
        """Save a timestamped UVCSnapshot and atomically update `latest.json`."""
        stamp = snapshot.captured_at.strftime("%Y%m%d_%H%M%S_%f")
        slug = _slugify_device_id(snapshot.device_id)
        target = self._base_dir / f"{stamp}_{slug}.json"
        payload = snapshot.model_dump_json(indent=2) + "\n"
        atomic_write_text(target, payload)
        atomic_write_text(self._base_dir / self.LATEST_FILENAME, payload)
        return target

    def list_snapshots(self) -> list[Path]:
        """Return timestamped backup files sorted newest-first (excluding latest.json)."""
        if not self._base_dir.exists():
            return []
        files = [
            p
            for p in self._base_dir.glob("*.json")
            if p.is_file() and p.name != self.LATEST_FILENAME
        ]
        return sorted(files, key=lambda p: p.name, reverse=True)

    def load_latest(self, device_id: str | None = None) -> UVCSnapshot:
        """Load the most recent UVCSnapshot (optionally filtered by device_id)."""
        if device_id is None:
            latest_path = self._base_dir / self.LATEST_FILENAME
            if latest_path.is_file():
                return self._read_snapshot(latest_path)

        for candidate in self.list_snapshots():
            snap = self._read_snapshot(candidate)
            if device_id is None or snap.device_id == device_id:
                return snap

        suffix = f" for device {device_id!r}" if device_id else ""
        raise ProfileError(f"No UVC backup snapshots found{suffix} in {self._base_dir}")

    @staticmethod
    def _read_snapshot(path: Path) -> UVCSnapshot:
        try:
            return UVCSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ProfileError(f"Invalid UVC backup snapshot {path}: {exc}") from exc


@contextmanager
def uvc_rollback_guard(
    controller: UVCController,
    backup_manager: UVCBackupManager | None = None,
) -> Iterator[UVCSnapshot]:
    """Snapshot UVC state on entry and automatically restore it on error or Ctrl+C."""
    initial = controller.snapshot()
    if backup_manager is not None:
        backup_manager.save_snapshot(initial)
    try:
        yield initial
    except BaseException:
        # Preserve the original exception (including KeyboardInterrupt) during rollback.
        with suppress(Exception):
            controller.restore_snapshot(initial)
        raise
