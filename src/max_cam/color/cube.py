"""Adobe .cube 1.0 (33x33x33) reader, writer, versioned naming, and disk verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from max_cam.color.obs_filters import apply_lut_trilinear, validate_lut_array
from max_cam.exceptions import CalibrationError

CUBE_DEFAULT_SIZE = 33
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True, slots=True)
class CubeValidationReport:
    """Result of mandatory post-export .cube disk reload and trilinear verification."""

    path: Path
    size: int
    min_value: float
    max_value: float
    is_monotonic_r: bool
    is_monotonic_g: bool
    is_monotonic_b: bool
    corners_ok: bool
    passed: bool


def identity_lut(size: int = CUBE_DEFAULT_SIZE) -> np.ndarray:
    """Return an identity 3D LUT of shape (size, size, size, 3) in float32."""
    if size < 2:
        raise ValueError(f"LUT size must be >= 2, got {size}")
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack((r, g, b), axis=-1).astype(np.float32)


def versioned_lut_filename(profile_name: str, timestamp: datetime | None = None) -> str:
    """Build `<profile>_<YYYYMMDD_HHMMSS>.cube` filename to prevent stale OBS LUT caching."""
    slug = _SAFE_NAME_RE.sub("_", profile_name).strip("_") or "profile"
    ts = timestamp or datetime.now(UTC)
    return f"{slug}_{ts.strftime('%Y%m%d_%H%M%S')}.cube"


def write_cube(
    path: Path | str,
    lut: np.ndarray,
    *,
    title: str = "AutoCamCal-OBS 3D LUT",
    verify: bool = True,
) -> CubeValidationReport | None:
    """Write a 3D LUT in Adobe Cube 1.0 format and optionally run mandatory verification."""
    table = validate_lut_array(lut)
    n = table.shape[0]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Adobe .cube 3D ordering: R varies fastest, then G, then B.
    # Transpose (r, g, b, 3) -> (b, g, r, 3) and reshape to (N^3, 3).
    ordered = np.transpose(table, (2, 1, 0, 3)).reshape(-1, 3)

    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {n}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in ordered)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if verify:
        return verify_cube_file(target, expected_size=n)
    return None


def read_cube(path: Path | str) -> np.ndarray:
    """Read an Adobe .cube 1.0 3D LUT from disk into shape (N, N, N, 3) float32."""
    source = Path(path)
    if not source.is_file():
        raise CalibrationError(f".cube file does not exist: {source}")

    size: int | None = None
    domain_min = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    domain_max = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    rows: list[list[float]] = []

    for raw_line in source.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE"):
            continue
        if upper.startswith("LUT_3D_SIZE"):
            parts = line.split()
            if len(parts) != 2:
                raise CalibrationError(f"Malformed LUT_3D_SIZE line: {line!r}")
            try:
                size = int(parts[1])
            except ValueError as exc:
                raise CalibrationError(f"Invalid LUT_3D_SIZE value: {line!r}") from exc
            continue
        if upper.startswith("DOMAIN_MIN"):
            domain_min = _parse_vec3(line, "DOMAIN_MIN")
            continue
        if upper.startswith("DOMAIN_MAX"):
            domain_max = _parse_vec3(line, "DOMAIN_MAX")
            continue
        if upper.startswith("LUT_1D_SIZE"):
            raise CalibrationError("1D .cube LUTs are not supported")

        parts = line.split()
        if len(parts) != 3:
            raise CalibrationError(f"Invalid .cube data row: {line!r}")
        try:
            vals = [float(parts[0]), float(parts[1]), float(parts[2])]
        except ValueError as exc:
            raise CalibrationError(f"Non-numeric .cube entry: {line!r}") from exc
        if not all(np.isfinite(vals)):
            raise CalibrationError(f"Non-finite (NaN/Inf) value in .cube: {line!r}")
        rows.append(vals)

    if size is None or size < 2:
        raise CalibrationError(f"Missing or invalid LUT_3D_SIZE in {source}")
    if not (np.allclose(domain_min, [0.0, 0.0, 0.0]) and np.allclose(domain_max, [1.0, 1.0, 1.0])):
        raise CalibrationError(
            f"Unsupported .cube domain [{domain_min.tolist()}, {domain_max.tolist()}]; "
            "expected [0, 1]^3"
        )

    expected_rows = size**3
    if len(rows) != expected_rows:
        raise CalibrationError(
            f"Expected {expected_rows} entries for LUT_3D_SIZE {size}, found {len(rows)}"
        )

    flat = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    # Convert (b, g, r, 3) -> (r, g, b, 3)
    return np.transpose(flat, (2, 1, 0, 3)).copy()


def _parse_vec3(line: str, keyword: str) -> np.ndarray:
    parts = line.split()
    if len(parts) != 4:
        raise CalibrationError(f"Malformed {keyword} line: {line!r}")
    try:
        return np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
    except ValueError as exc:
        raise CalibrationError(f"Non-numeric {keyword} line: {line!r}") from exc


def verify_cube_file(
    path: Path | str,
    *,
    expected_size: int | None = CUBE_DEFAULT_SIZE,
    tolerance: float = 1e-5,
) -> CubeValidationReport:
    """Reload a .cube file from disk and verify bounds, 3-axis monotonicity, and 8 corners."""
    target = Path(path)
    lut = read_cube(target)
    size = int(lut.shape[0])
    if expected_size is not None and size != expected_size:
        raise CalibrationError(f"Expected LUT_3D_SIZE {expected_size}, got {size}")

    min_val = float(np.min(lut))
    max_val = float(np.max(lut))
    in_bounds = (min_val >= -tolerance) and (max_val <= 1.0 + tolerance)

    mono_r = bool(np.all(np.diff(lut[..., 0], axis=0) >= -tolerance))
    mono_g = bool(np.all(np.diff(lut[..., 1], axis=1) >= -tolerance))
    mono_b = bool(np.all(np.diff(lut[..., 2], axis=2) >= -tolerance))

    # Evaluate all 8 corners through the trilinear LUT applicator
    corners_in = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    corners_out = apply_lut_trilinear(corners_in, lut, amount=1.0)
    black = corners_out[0]
    red = corners_out[1]
    green = corners_out[2]
    blue = corners_out[3]
    white = corners_out[7]

    corners_ok = bool(
        np.all(np.isfinite(corners_out))
        and np.all(white > black + 0.1)
        and red[0] > max(red[1], red[2])
        and green[1] > max(green[0], green[2])
        and blue[2] > max(blue[0], blue[1])
    )

    passed = in_bounds and mono_r and mono_g and mono_b and corners_ok
    report = CubeValidationReport(
        path=target,
        size=size,
        min_value=min_val,
        max_value=max_val,
        is_monotonic_r=mono_r,
        is_monotonic_g=mono_g,
        is_monotonic_b=mono_b,
        corners_ok=corners_ok,
        passed=passed,
    )
    if not passed:
        raise CalibrationError(f".cube verification failed for {target}: {report}")
    return report
