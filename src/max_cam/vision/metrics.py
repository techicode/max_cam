"""Computer vision metrics for focus, white-sheet anti-clipping, noise, and skin tone."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from max_cam.color.obs_filters import normalize_srgb_image
from max_cam.color.spaces import (
    SKIN_TONE_TARGET_ANGLE_DEG,
    skin_tone_angle_deg,
    srgb_to_ycbcr_bt709,
)

_FACE_CASCADE: Any = None
_FACE_CASCADE_CHECKED = False


def _get_face_cascade() -> Any | None:
    global _FACE_CASCADE, _FACE_CASCADE_CHECKED
    if not _FACE_CASCADE_CHECKED:
        _FACE_CASCADE_CHECKED = True
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        data_mod = getattr(cv2, "data", None)
        if cascade_cls is not None and data_mod is not None:
            xml_path = getattr(data_mod, "haarcascades", "") + "haarcascade_frontalface_default.xml"
            cascade = cascade_cls(xml_path)
            if not cascade.empty():
                _FACE_CASCADE = cascade
    return _FACE_CASCADE


@dataclass(frozen=True, slots=True)
class FaceROI:
    """Bounding box for detected or fallback portrait face region."""

    x: int
    y: int
    w: int
    h: int
    detected: bool

    def slice_image(self, image: np.ndarray) -> np.ndarray:
        """Crop an image array to this ROI."""
        return image[self.y : self.y + self.h, self.x : self.x + self.w]


@dataclass(frozen=True, slots=True)
class WhiteSheetReport:
    """Validation metrics for the central white-sheet ROI (anti-clipping + balance)."""

    mean_rgb_8bit: tuple[float, float, float]
    clipped_fraction: float
    in_linear_zone: bool
    status: str
    wb_error_rgb: float


def _detect_skin_chroma_roi(img: np.ndarray) -> FaceROI | None:
    """Locate largest skin-toned head/face region, excluding saturated clothing."""
    h, w, _ = img.shape
    scale = 1.0
    work = img
    if w > 320:
        scale = 320.0 / float(w)
        new_h = max(24, int(round(h * scale)))
        work = cv2.resize(img, (320, new_h), interpolation=cv2.INTER_AREA)

    wh, ww, _ = work.shape
    ycc = srgb_to_ycbcr_bt709(work)
    luma, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    angle_deg = np.degrees(np.arctan2(cr, cb)) % 360.0
    # Restrict to human skin chroma quadrant (~105..150 deg) and avoid saturated red/orange shirts.
    mask = (
        (luma > 0.16)
        & (luma < 0.96)
        & (cb > -0.19)
        & (cb < -0.005)
        & (cr > 0.015)
        & (cr < 0.165)
        & (angle_deg >= 105.0)
        & (angle_deg <= 150.0)
    ).astype(np.uint8) * 255

    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Score contours preferring upper/middle portrait region and reasonable head size
    best_contour = max(
        contours,
        key=lambda c: cv2.contourArea(c)
        * (1.25 if cv2.boundingRect(c)[1] < int(wh * 0.55) else 0.6),
    )
    if cv2.contourArea(best_contour) < 0.012 * float(wh * ww):
        return None

    fx, fy, fw, fh = cv2.boundingRect(best_contour)
    # Trim neck/collar extension if contour stretches too tall vertically
    max_head_h = int(round(fw * 1.35))
    if fh > max_head_h:
        fh = max_head_h

    inv = 1.0 / scale
    full_x = max(0, int(round(fx * inv)))
    full_y = max(0, int(round(fy * inv)))
    full_w = min(w - full_x, int(round(fw * inv)))
    full_h = min(h - full_y, int(round(fh * inv)))
    if full_w < 16 or full_h < 16:
        return None
    return FaceROI(x=full_x, y=full_y, w=full_w, h=full_h, detected=True)


def detect_face_roi(rgb: np.ndarray) -> FaceROI:
    """Detect face ROI via Haar (if available), YCbCr skin contour, or centered fallback."""
    img = normalize_srgb_image(rgb)
    h, w, _ = img.shape

    cascade = _get_face_cascade()
    if cascade is not None:
        scale = min(1.0, 320.0 / float(w))
        if scale < 1.0:
            small = cv2.resize(
                img,
                (320, max(24, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = img
        u8 = np.clip(np.rint(small * 255.0), 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(24, 24),
        )
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            inv = 1.0 / scale
            return FaceROI(
                x=int(round(fx * inv)),
                y=int(round(fy * inv)),
                w=min(w, int(round(fw * inv))),
                h=min(h, int(round(fh * inv))),
                detected=True,
            )

    skin_roi = _detect_skin_chroma_roi(img)
    if skin_roi is not None:
        return skin_roi

    fw = max(16, int(round(w * 0.28)))
    fh = max(16, int(round(h * 0.46)))
    fx = max(0, (w - fw) // 2)
    fy = max(0, int(round(h * 0.48)) - fh // 2)
    return FaceROI(x=fx, y=fy, w=min(fw, w - fx), h=min(fh, h - fy), detected=False)


def extract_skin_pixels(rgb: np.ndarray, roi: FaceROI | None = None) -> np.ndarray:
    """Extract likely skin pixels (N, 3) float32 in [0, 1] from a face ROI."""
    img = normalize_srgb_image(rgb)
    box = roi or detect_face_roi(img)
    crop = box.slice_image(img)
    ch, cw, _ = crop.shape
    inner = crop[int(ch * 0.14) : int(ch * 0.82), int(cw * 0.18) : int(cw * 0.82)]
    if inner.size == 0:
        inner = crop

    ycc = srgb_to_ycbcr_bt709(inner)
    luma = ycc[..., 0]
    cr = ycc[..., 2]
    mask = (luma > 0.18) & (cr > -0.04)
    selected = inner[mask]
    if selected.shape[0] < 16:
        selected = inner[luma > 0.15]
    if selected.shape[0] == 0:
        return inner.reshape(-1, 3)
    return selected.reshape(-1, 3)


def evaluate_white_sheet_roi(rgb: np.ndarray, roi_fraction: float = 0.36) -> WhiteSheetReport:
    """Validate white-sheet ROI against linear-zone (140-210) and <1% >= 245 anti-clipping."""
    if not (0.05 <= roi_fraction <= 1.0):
        raise ValueError(f"roi_fraction must be in [0.05, 1.0], got {roi_fraction}")
    img = normalize_srgb_image(rgb)
    h, w, _ = img.shape
    rh = max(4, int(round(h * roi_fraction)))
    rw = max(4, int(round(w * roi_fraction)))
    y0 = (h - rh) // 2
    x0 = (w - rw) // 2
    roi_8bit = img[y0 : y0 + rh, x0 : x0 + rw] * 255.0

    means = tuple(float(v) for v in np.mean(roi_8bit, axis=(0, 1)))
    max_channel_per_px = np.max(roi_8bit, axis=-1)
    clipped_fraction = float(np.mean(max_channel_per_px >= 245.0))

    min_mean = min(means)
    max_mean = max(means)
    wb_error = max_mean - min_mean

    if clipped_fraction >= 0.01 or max_mean > 210.0:
        status = "overexposed"
        in_linear = False
    elif min_mean < 140.0:
        status = "underexposed"
        in_linear = False
    else:
        status = "ok"
        in_linear = True

    return WhiteSheetReport(
        mean_rgb_8bit=(means[0], means[1], means[2]),
        clipped_fraction=clipped_fraction,
        in_linear_zone=in_linear,
        status=status,
        wb_error_rgb=float(wb_error),
    )


def laplacian_sharpness(rgb: np.ndarray, roi: FaceROI | None = None) -> float:
    """Compute Laplacian variance sharpness on the face ROI in [0, 255] luma scale."""
    img = normalize_srgb_image(rgb)
    box = roi or detect_face_roi(img)
    crop = box.slice_image(img)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float64) * 255.0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def temporal_noise_std(
    frames: Sequence[np.ndarray] | np.ndarray,
    static_mask: np.ndarray | None = None,
) -> float:
    """Measure pixel-by-pixel temporal noise std across consecutive frames in static areas."""
    stack = np.stack([normalize_srgb_image(f) for f in frames], axis=0)
    if stack.shape[0] < 2:
        raise ValueError("temporal_noise_std requires at least 2 frames")

    if static_mask is None:
        _, _, w, _ = stack.shape
        border = max(4, int(w * 0.16))
        left = stack[:, :, :border, :]
        right = stack[:, :, w - border :, :]
        static_pixels = np.concatenate((left, right), axis=2)
        return float(np.mean(np.std(static_pixels, axis=0)))

    mask = np.asarray(static_mask, dtype=bool)
    if mask.shape != stack.shape[1:3]:
        raise ValueError(
            f"static_mask shape {mask.shape} != frame spatial shape {stack.shape[1:3]}"
        )
    selected = stack[:, mask, :]
    return float(np.mean(np.std(selected, axis=0)))


def motion_blur_score(
    rgb: np.ndarray,
    *,
    roi: FaceROI | None = None,
    sharp_reference: float | None = None,
) -> float:
    """Estimate normalized motion-blur penalty in [0, 1] (0 = crisp, 1 = heavily blurred)."""
    sharp = laplacian_sharpness(rgb, roi=roi)
    if sharp_reference is not None and sharp_reference > 1e-8:
        ratio = sharp / sharp_reference
        return float(np.clip(1.0 - ratio, 0.0, 1.0))

    img = normalize_srgb_image(rgb)
    box = roi or detect_face_roi(img)
    gray = cv2.cvtColor(box.slice_image(img), cv2.COLOR_RGB2GRAY).astype(np.float64)
    gx = float(np.mean(np.abs(np.diff(gray, axis=1))))
    gy = float(np.mean(np.abs(np.diff(gray, axis=0))))
    denom = gx + gy + 1e-8
    anisotropy = max(0.0, (gy - gx) / denom)
    return float(np.clip(anisotropy * 1.5, 0.0, 1.0))


def skin_clipping_and_luma(rgb: np.ndarray, roi: FaceROI | None = None) -> tuple[float, float]:
    """Return (mean_skin_luma, face_clipped_fraction) where clipping checks pixels >= 250/255."""
    img = normalize_srgb_image(rgb)
    box = roi or detect_face_roi(img)
    skin = extract_skin_pixels(img, roi=box)
    skin_ycc = srgb_to_ycbcr_bt709(skin)
    mean_luma = float(np.mean(skin_ycc[..., 0]))

    crop = box.slice_image(img)
    clipped_fraction = float(np.mean(np.max(crop, axis=-1) >= (250.0 / 255.0)))
    return mean_luma, clipped_fraction


def evaluate_skin_tone_ycbcr(rgb: np.ndarray, roi: FaceROI | None = None) -> tuple[float, float]:
    """Return (mean_angle_deg, abs_error_from_123_deg) for skin pixels in Rec.709 YCbCr."""
    skin = extract_skin_pixels(rgb, roi=roi)
    angles = skin_tone_angle_deg(skin)
    rad = np.radians(angles.astype(np.float64))
    mean_angle = float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)
    diff = abs((mean_angle - SKIN_TONE_TARGET_ANGLE_DEG + 180.0) % 360.0 - 180.0)
    return mean_angle, float(diff)
