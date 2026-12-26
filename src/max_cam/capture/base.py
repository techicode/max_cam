"""Abstract frame capture interface enforcing OBS Rec.709 color parity."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import TracebackType

import numpy as np

from max_cam.models import DecodeSettings


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    """Single decoded RGB frame paired with capture timestamp and decode contract."""

    rgb: np.ndarray
    timestamp_s: float
    decode_settings: DecodeSettings

    def __post_init__(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got shape {self.rgb.shape}")
        if self.rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB frame, got dtype {self.rgb.dtype}")


class FrameProvider(ABC):
    """Hardware-agnostic interface for streaming decoded Rec.709 RGB frames."""

    def __init__(self, decode_settings: DecodeSettings | None = None) -> None:
        self._decode_settings = decode_settings or DecodeSettings()

    @property
    def decode_settings(self) -> DecodeSettings:
        """Explicit MJPEG / Rec.709 / Partial-or-Full decoding configuration."""
        return self._decode_settings

    @abstractmethod
    def open(self) -> None:
        """Open video stream with exclusive access (raise CameraBusyError if locked)."""

    @abstractmethod
    def close(self) -> None:
        """Release video stream handle."""

    def __enter__(self) -> FrameProvider:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @abstractmethod
    def read_frame(self) -> CapturedFrame:
        """Read the next decoded Rec.709 RGB frame."""

    @abstractmethod
    def flush_buffer(self, count: int = 4) -> int:
        """Discard stale buffered frames after a UVC setting change."""

    def read_averaged_frames(self, count: int) -> np.ndarray:
        """Capture `count` frames and return their float32 average normalized to [0.0, 1.0]."""
        if count < 1:
            raise ValueError("count must be >= 1")
        acc: np.ndarray | None = None
        for _ in range(count):
            frame = self.read_frame().rgb.astype(np.float32) / 255.0
            acc = frame if acc is None else (acc + frame)
        assert acc is not None
        return acc / float(count)
