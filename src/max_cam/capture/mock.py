"""Synthetic FrameProvider generating physically responsive degraded webcam scenes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from max_cam.capture.base import CapturedFrame, FrameProvider
from max_cam.color.spaces import linear_to_srgb, srgb_to_linear
from max_cam.exceptions import CameraBusyError
from max_cam.models import ColorRange, DecodeSettings, UVCControlName
from max_cam.uvc.base import UVCController


class SyntheticStage(StrEnum):
    """Calibration scene stage emulated by MockFrameProvider."""

    WHITE_SHEET = "white_sheet"
    NORMAL = "normal"
    CLOSE_UP = "close_up"
    SIDE_SHADOW = "side_shadow"


@dataclass(frozen=True, slots=True)
class SyntheticSceneProfile:
    """Configurable optical, lighting, and degradation characteristics of a mock scene."""

    name: str
    optimal_focus: int = 45
    ambient_wb_kelvin: float = 5200.0
    optimal_exposure: float = -6.0
    black_veil: float = 0.0
    residual_cast_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    base_noise_std: float = 0.008
    closeup_highlight_boost: float = 1.45
    shadow_darkening: float = 0.65


DEFAULT_SYNTHETIC_SCENES: dict[str, SyntheticSceneProfile] = {
    "cool_blue_tint": SyntheticSceneProfile(
        name="cool_blue_tint",
        optimal_focus=45,
        ambient_wb_kelvin=5600.0,
        optimal_exposure=-6.0,
        black_veil=0.03,
        residual_cast_rgb=(0.90, 0.98, 1.12),
        base_noise_std=0.008,
    ),
    "washed_grey_veil": SyntheticSceneProfile(
        name="washed_grey_veil",
        optimal_focus=55,
        ambient_wb_kelvin=4800.0,
        optimal_exposure=-6.0,
        black_veil=0.085,
        residual_cast_rgb=(1.02, 1.00, 0.97),
        base_noise_std=0.010,
    ),
    "low_exposure_noise": SyntheticSceneProfile(
        name="low_exposure_noise",
        optimal_focus=40,
        ambient_wb_kelvin=4300.0,
        optimal_exposure=-5.0,
        black_veil=0.02,
        residual_cast_rgb=(1.06, 0.99, 0.92),
        base_noise_std=0.018,
    ),
}


class MockFrameProvider(FrameProvider):
    """Hardware-free FrameProvider reacting to MockUVCController focus/WB/exposure/gain."""

    def __init__(
        self,
        controller: UVCController,
        *,
        scene: SyntheticSceneProfile | None = None,
        decode_settings: DecodeSettings | None = None,
        stage: SyntheticStage = SyntheticStage.NORMAL,
        seed: int = 2026,
        simulate_busy: bool = False,
        simulate_motion: bool = True,
    ) -> None:
        settings = decode_settings or DecodeSettings(
            width=320,
            height=180,
            fps=30,
            color_range=ColorRange.PARTIAL,
        )
        super().__init__(decode_settings=settings)
        self._controller = controller
        self._scene = scene or DEFAULT_SYNTHETIC_SCENES["cool_blue_tint"]
        self._stage = stage
        self._rng = np.random.default_rng(seed)
        self._simulate_busy = simulate_busy
        self._simulate_motion = simulate_motion
        self._is_open = False
        self._frame_idx = 0
        self._base_cache: dict[SyntheticStage, np.ndarray] = {}

    @property
    def stage(self) -> SyntheticStage:
        """Active synthetic scene stage (white sheet, normal, close-up, side shadow)."""
        return self._stage

    @stage.setter
    def stage(self, value: SyntheticStage) -> None:
        self._stage = value

    @property
    def scene(self) -> SyntheticSceneProfile:
        """Active synthetic lighting/degradation profile."""
        return self._scene

    def open(self) -> None:
        if self._simulate_busy:
            raise CameraBusyError("Simulated camera is busy (held by OBS)")
        self._is_open = True

    def close(self) -> None:
        self._is_open = False

    def flush_buffer(self, count: int = 4) -> int:
        if not self._is_open:
            raise RuntimeError("MockFrameProvider is not open")
        self._frame_idx += count
        return count

    def read_frame(self) -> CapturedFrame:
        if not self._is_open:
            raise RuntimeError("MockFrameProvider is not open")
        self._frame_idx += 1

        base_linear = self._get_base_linear(self._stage).copy()
        rgb_linear = self._apply_camera_physics(base_linear)
        srgb = linear_to_srgb(np.clip(rgb_linear, 0.0, 1.0))

        # Apply subtle grey veil in sRGB space (typical washed black level)
        if self._scene.black_veil > 0.0:
            srgb = self._scene.black_veil + (1.0 - self._scene.black_veil) * srgb

        # Add sensor noise scaled by UVC Gain
        gain_val = self._read_control_or(UVCControlName.GAIN, 0)
        noise_sigma = self._scene.base_noise_std * (1.0 + gain_val / 45.0)
        noise = self._rng.normal(0.0, noise_sigma, size=srgb.shape).astype(np.float32)
        noisy = np.clip(srgb + noise, 0.0, 1.0)

        uint8_rgb = np.clip(np.rint(noisy * 255.0), 0.0, 255.0).astype(np.uint8)
        return CapturedFrame(
            rgb=uint8_rgb,
            timestamp_s=self._frame_idx / float(self.decode_settings.fps),
            decode_settings=self.decode_settings,
        )

    def _read_control_or(self, control: UVCControlName, fallback: int) -> int:
        specs = self._controller.get_specs()
        if control not in specs:
            return fallback
        return self._controller.get_control(control).value

    def _apply_camera_physics(self, linear_img: np.ndarray) -> np.ndarray:
        focus = self._read_control_or(UVCControlName.FOCUS, self._scene.optimal_focus)
        wb_kelvin = self._read_control_or(UVCControlName.WHITE_BALANCE, 4000)
        exposure = self._read_control_or(UVCControlName.EXPOSURE, -5)
        gain = self._read_control_or(UVCControlName.GAIN, 0)

        out = linear_img

        # 1. Focus defocus blur (sharpest at optimal_focus)
        focus_err = abs(focus - self._scene.optimal_focus)
        if focus_err > 0:
            sigma = min(7.0, 0.065 * focus_err)
            if sigma >= 0.35:
                out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)

        # 2. Motion blur penalty when exposure is too slow (exposure > -5)
        if self._simulate_motion and exposure > -5 and self._stage != SyntheticStage.WHITE_SHEET:
            blur_k = 1 + 2 * (exposure - (-5))
            kernel = np.zeros((blur_k, blur_k), dtype=np.float32)
            kernel[blur_k // 2, :] = 1.0 / float(blur_k)
            out = cv2.filter2D(out, -1, kernel)

        # 3. White balance hardware scaling + residual scene cast
        kelvin_ratio = (float(wb_kelvin) - self._scene.ambient_wb_kelvin) / 3500.0
        r_wb = float(np.clip(1.0 + 0.55 * kelvin_ratio, 0.55, 1.65))
        b_wb = float(np.clip(1.0 - 0.55 * kelvin_ratio, 0.55, 1.65))
        cast = self._scene.residual_cast_rgb
        wb_gains = np.array([r_wb * cast[0], 1.0 * cast[1], b_wb * cast[2]], dtype=np.float32)
        out = out * wb_gains[np.newaxis, np.newaxis, :]

        # 4. Exposure & Gain light scaling
        exp_scale = float(2.0 ** ((exposure - self._scene.optimal_exposure) * 0.65))
        gain_scale = 1.0 + (float(gain) / 160.0)
        out = out * (exp_scale * gain_scale)

        return out

    def _get_base_linear(self, stage: SyntheticStage) -> np.ndarray:
        if stage in self._base_cache:
            return self._base_cache[stage]

        h, w = self.decode_settings.height, self.decode_settings.width
        srgb = np.zeros((h, w, 3), dtype=np.float32)

        # Textured studio background (dark neutral wall + shelf gradient)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wall = 0.08 + 0.05 * (1.0 - yy / float(h)) + 0.015 * np.sin(xx * 0.12) * np.cos(yy * 0.12)
        srgb[..., 0] = wall * 0.96
        srgb[..., 1] = wall
        srgb[..., 2] = wall * 1.04

        if stage == SyntheticStage.WHITE_SHEET:
            # Central white paper card (clean neutral reflectance ~0.72 sRGB -> ~184/255)
            y0, y1 = int(h * 0.16), int(h * 0.84)
            x0, x1 = int(w * 0.22), int(w * 0.78)
            sheet_grad = 0.74 - 0.04 * np.abs((xx[y0:y1, x0:x1] - w * 0.5) / (w * 0.3))
            for ch in range(3):
                srgb[y0:y1, x0:x1, ch] = sheet_grad
        else:
            self._draw_synthetic_subject(srgb, stage)

        linear = srgb_to_linear(np.clip(srgb, 0.0, 1.0)).astype(np.float32)
        self._base_cache[stage] = linear
        return linear

    def _draw_synthetic_subject(self, srgb: np.ndarray, stage: SyntheticStage) -> None:
        h, w, _ = srgb.shape
        cx = int(w * 0.5)
        cy = int(h * 0.48)
        rx = int(w * (0.20 if stage == SyntheticStage.CLOSE_UP else 0.14))
        ry = int(h * (0.31 if stage == SyntheticStage.CLOSE_UP else 0.23))

        # Shoulders / shirt (dark slate blue-grey)
        cv2.ellipse(
            srgb,
            (cx, int(h * 0.92)),
            (int(rx * 1.9), int(ry * 1.1)),
            0,
            0,
            360,
            (0.14, 0.17, 0.22),
            -1,
        )

        # Neck + head skin base (natural target skin tone ~123 deg YCbCr, ~60% luma)
        skin_color = (0.76, 0.56, 0.46)
        cv2.rectangle(
            srgb,
            (cx - rx // 3, cy + int(ry * 0.65)),
            (cx + rx // 3, int(h * 0.85)),
            (0.68, 0.49, 0.40),
            -1,
        )
        cv2.ellipse(srgb, (cx, cy), (rx, ry), 0, 0, 360, skin_color, -1)

        # Forehead subtle specular zone (stronger in CLOSE_UP to exercise highlight roll-off)
        forehead_center = (cx, cy - int(ry * 0.42))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fh_dist = ((xx - forehead_center[0]) / max(1.0, rx * 0.55)) ** 2 + (
            (yy - forehead_center[1]) / max(1.0, ry * 0.32)
        ) ** 2
        fh_mask = np.exp(-1.8 * fh_dist)[..., np.newaxis]
        boost = self._scene.closeup_highlight_boost if stage == SyntheticStage.CLOSE_UP else 1.07
        srgb[:] = np.clip(srgb * (1.0 + (boost - 1.0) * fh_mask), 0.0, 1.0)

        # Side shadow gradient across cheek/neck in SIDE_SHADOW stage
        if stage == SyntheticStage.SIDE_SHADOW:
            shade = np.clip(1.0 - self._scene.shadow_darkening * ((xx - cx * 0.7) / w), 0.35, 1.0)
            srgb *= shade[..., np.newaxis]

        # Facial features (eyes, brows, glasses rim, mouth) for high-frequency Laplacian sharpness
        eye_dx = int(rx * 0.36)
        eye_y = cy - int(ry * 0.12)
        eye_r = max(2, int(rx * 0.10))
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            cv2.circle(srgb, (ex, eye_y), eye_r + 2, (0.92, 0.90, 0.89), -1)
            cv2.circle(srgb, (ex, eye_y), eye_r, (0.12, 0.10, 0.09), -1)
            cv2.rectangle(
                srgb,
                (ex - eye_r * 2, eye_y - eye_r * 2),
                (ex + eye_r * 2, eye_y + eye_r * 2),
                (0.10, 0.10, 0.12),
                1,
            )
        cv2.ellipse(
            srgb,
            (cx, cy + int(ry * 0.42)),
            (max(4, int(rx * 0.25)), max(2, int(ry * 0.08))),
            0,
            0,
            180,
            (0.45, 0.24, 0.22),
            2,
        )
