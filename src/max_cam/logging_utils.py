"""Structured live logging configuration for CLI, disk log files, and GUI drawer."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


class _FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes immediately so live logs are visible without buffering."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


class _FlushingFileHandler(logging.FileHandler):
    """FileHandler that flushes immediately after every log record."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


class _CallbackHandler(logging.Handler):
    """Log handler forwarding formatted records to an optional GUI sink callback."""

    def __init__(self, callback: Callable[[str], None]) -> None:
        super().__init__()
        self._callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._callback(msg)
        except Exception:
            self.handleError(record)


def shutdown_logging() -> None:
    """Close and detach all handlers on the `max_cam` logger hierarchy."""
    logger = logging.getLogger("max_cam")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        with suppress(Exception):
            handler.close()


def configure_logging(
    enabled: bool = True,
    *,
    log_file: Path | None = None,
    logs_dir: Path = Path("logs"),
    level: int = logging.INFO,
    stream: TextIO | None = None,
    gui_sink: Callable[[str], None] | None = None,
) -> Path | None:
    """Configure live flushing logging for `max_cam` across console, file, and optional GUI."""
    shutdown_logging()
    logger = logging.getLogger("max_cam")
    logger.propagate = False

    if not enabled:
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.WARNING)
        return None

    logger.setLevel(level)
    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stream_handler = _FlushingStreamHandler(stream or sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    target_file = log_file
    if target_file is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        target_file = logs_dir / f"max_cam_{stamp}.log"
    target_file.parent.mkdir(parents=True, exist_ok=True)

    file_handler = _FlushingFileHandler(target_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if gui_sink is not None:
        cb_handler = _CallbackHandler(gui_sink)
        cb_handler.setLevel(level)
        cb_handler.setFormatter(formatter)
        logger.addHandler(cb_handler)

    logger.info("Live logging initialized -> %s", target_file)
    return target_file
