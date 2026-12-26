"""Didactic real-time camera overlays for posture/framing, white-sheet ROI, and countdown."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from max_cam.color.obs_filters import normalize_srgb_image
from max_cam.color.spaces import srgb_to_ycbcr_bt709
from max_cam.vision.metrics import FaceROI, WhiteSheetReport, detect_face_roi


class OverlayMode(StrEnum):
    """Visual overlay preset shown on top of the live camera feed."""

    FRAMING = "framing"
    WHITE_SHEET = "white_sheet"
    COUNTDOWN = "countdown"
    PREVIEW = "preview"


@dataclass(frozen=True, slots=True)
class FramingStatus:
    """Real-time posture and camera framing evaluation."""

    face_roi: FaceROI
    centered: bool
    hint: str
    luma: float


def analyze_framing(rgb: np.ndarray) -> FramingStatus:
    """Evaluate user centering, distance, and brightness for the live framing guide."""
    arr = np.asarray(rgb)
    h, w, _ = arr.shape
    roi = detect_face_roi(arr)
    roi_crop = roi.slice_image(arr)
    step = max(1, roi_crop.shape[0] // 48)
    sampled = normalize_srgb_image(roi_crop[::step, ::step])
    luma = float(np.mean(srgb_to_ycbcr_bt709(sampled)[..., 0]))

    cx = (roi.x + roi.w * 0.5) / float(w)
    cy = (roi.y + roi.h * 0.5) / float(h)
    height_ratio = roi.h / float(h)

    dx = cx - 0.50
    dy = cy - 0.45

    hints: list[str] = []
    if not roi.detected:
        hints.append("Rostro no detectado claramente; mira de frente con buena luz")
    else:
        if dx < -0.12:
            hints.append("Muévete un poco a tu derecha / centra la cámara")
        elif dx > 0.12:
            hints.append("Muévete un poco a tu izquierda / centra la cámara")
        if dy < -0.15:
            hints.append("Inclina la cámara un poco hacia arriba (o baja el encuadre)")
        elif dy > 0.15:
            hints.append("Inclina la cámara un poco hacia abajo (ojos en el tercio superior)")
        if height_ratio < 0.18:
            hints.append("Acércate un poco más a la cámara")
        elif height_ratio > 0.65:
            hints.append("Aléjate un poco para dejar aire arriba")

    centered = roi.detected and len(hints) == 0
    hint_text = "Encuadre OK — postura centrada" if centered else " | ".join(hints)
    return FramingStatus(face_roi=roi, centered=centered, hint=hint_text, luma=luma)


def _ascii_for_cv2(text: str) -> str:
    """Transliterate UTF-8 punctuation/accents to ASCII for cv2.putText."""
    table = str.maketrans(
        {
            "—": "-",
            "–": "-",
            "á": "a",
            "é": "e",
            "í": "i",
            "ó": "o",
            "ú": "u",
            "Á": "A",
            "É": "E",
            "Í": "I",
            "Ó": "O",
            "Ú": "U",
            "ñ": "n",
            "Ñ": "N",
            "°": " deg",
        }
    )
    return text.translate(table).encode("ascii", errors="ignore").decode("ascii")


def _draw_banner(canvas: np.ndarray, text: str, bg_rgb: tuple[int, int, int]) -> None:
    _, w, _ = canvas.shape
    cv2.rectangle(canvas, (0, 0), (w, 32), bg_rgb, -1)
    cv2.putText(
        canvas,
        _ascii_for_cv2(text)[:86],
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 248, 250),
        1,
        cv2.LINE_AA,
    )


def render_didactic_overlay(
    rgb: np.ndarray,
    *,
    mode: OverlayMode,
    framing: FramingStatus | None = None,
    white_sheet: WhiteSheetReport | None = None,
    countdown_text: str | None = None,
    status_banner: str | None = None,
    max_width: int | None = None,
) -> np.ndarray:
    """Render rule-of-thirds, face box, white-sheet traffic light, and countdown on RGB uint8."""
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        canvas = arr
    else:
        canvas = np.clip(np.rint(normalize_srgb_image(arr) * 255.0), 0, 255).astype(np.uint8)

    orig_h, orig_w, _ = canvas.shape
    scale = 1.0
    if max_width is not None and orig_w > max_width:
        scale = float(max_width) / float(orig_w)
        new_h = max(24, int(round(orig_h * scale)))
        canvas = cv2.resize(canvas, (max_width, new_h), interpolation=cv2.INTER_AREA)
    else:
        canvas = canvas.copy()

    h, w, _ = canvas.shape

    if mode in (OverlayMode.FRAMING, OverlayMode.COUNTDOWN):
        grid_color = (90, 110, 130)
        for frac in (1 / 3, 2 / 3):
            gx = int(round(w * frac))
            gy = int(round(h * frac))
            cv2.line(canvas, (gx, 32), (gx, h), grid_color, 1)
            cv2.line(canvas, (0, gy), (w, gy), grid_color, 1)

        if framing is not None:
            roi = framing.face_roi
            rx = int(round(roi.x * scale))
            ry = int(round(roi.y * scale))
            rw = int(round(roi.w * scale))
            rh = int(round(roi.h * scale))
            box_color = (70, 225, 130) if framing.centered else (245, 185, 65)
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), box_color, 2)
            cv2.putText(
                canvas,
                "ROSTRO OK" if framing.centered else "AJUSTA ENCUADRE",
                (rx, max(46, ry - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                box_color,
                2,
                cv2.LINE_AA,
            )

    if mode is OverlayMode.WHITE_SHEET:
        rh = max(16, int(round(h * 0.36)))
        rw = max(16, int(round(w * 0.36)))
        y0 = (h - rh) // 2
        x0 = (w - rw) // 2

        if white_sheet is None:
            sheet_color = (90, 190, 250)
            label = "Coloca la hoja blanca dentro del recuadro"
        elif white_sheet.in_linear_zone:
            sheet_color = (70, 225, 130)
            r, g, b = white_sheet.mean_rgb_8bit
            label = f"HOJA OK ({r:.0f},{g:.0f},{b:.0f}) clip {white_sheet.clipped_fraction:.1%}"
        elif white_sheet.status == "overexposed":
            sheet_color = (240, 75, 75)
            label = f"QUEMADA ({white_sheet.clipped_fraction:.1%} >=245) - aleja o inclina hoja"
        else:
            sheet_color = (245, 185, 65)
            r, g, b = white_sheet.mean_rgb_8bit
            label = f"OSCURA ({r:.0f},{g:.0f},{b:.0f}) < 140 - acerca hoja o da mas luz"

        cv2.rectangle(canvas, (x0, y0), (x0 + rw, y0 + rh), sheet_color, 3)
        cv2.putText(
            canvas,
            label,
            (max(10, x0 - 20), max(52, y0 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            sheet_color,
            2,
            cv2.LINE_AA,
        )

    if countdown_text:
        cx, cy = w // 2, h // 2
        cv2.circle(canvas, (cx, cy), 44, (20, 24, 30), -1)
        cv2.circle(canvas, (cx, cy), 44, (110, 230, 165), 3)
        (tw, th), _ = cv2.getTextSize(countdown_text, cv2.FONT_HERSHEY_SIMPLEX, 1.35, 3)
        cv2.putText(
            canvas,
            countdown_text,
            (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.35,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )

    if status_banner:
        _draw_banner(canvas, status_banner, (24, 28, 36))
    elif framing is not None and mode is OverlayMode.FRAMING:
        _draw_banner(
            canvas,
            framing.hint,
            (24, 72, 42) if framing.centered else (78, 56, 20),
        )

    return canvas
