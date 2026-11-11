"""Logging helpers.

Default level is WARNING so that examples stay quiet; ``--debug`` switches on the
shape/step diagnostics the spec requires to be *available* but not noisy.
"""

from __future__ import annotations

import logging

LOGGER_NAME = "mini_llm_infra"

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


def configure_logging(level: str | int = "WARNING") -> None:
    """Configure the project logger once; safe to call repeatedly."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.WARNING)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(handler)
    logger.propagate = False
