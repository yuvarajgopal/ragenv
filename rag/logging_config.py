"""Shared logging setup. Call setup_logging() once at process entry.

Level comes from LOG_LEVEL (default INFO). Format is consistent across the API
server and the RAG engine so logs aggregate cleanly.
"""
from __future__ import annotations

import logging
import os

_CONFIGURED = False

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S%z"


def setup_logging(level: str | None = None) -> None:
    """Configure the root logger once. Idempotent."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    lvl = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(level=lvl, format=_FORMAT, datefmt=_DATEFMT)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Module logger; ensures logging is configured first."""
    setup_logging()
    return logging.getLogger(name)
