"""Logging — one setup call, reused everywhere.

Convention: every module does `log = get_logger(__name__)` at top-level.
"""
from __future__ import annotations

import logging
import sys
from typing import Final

from chicago_safety.config.settings import settings

_CONFIGURED: bool = False
_FMT: Final[str] = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_DATEFMT: Final[str] = "%H:%M:%S"


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    root = logging.getLogger()
    root.setLevel(settings.log_level)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
    # Wipe any pre-existing handlers (e.g. pytest's caplog can dupe)
    root.handlers = [handler]
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    return logging.getLogger(name)
