"""Structured logging helpers with the rich backend."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rich.logging import RichHandler

_LOG_FORMAT = "%(asctime)s  %(name)s  %(levelname)s  %(message)s"


def get_logger(name: str, log_file: Path | str | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return a logger configured once per process.

    The logger writes coloured lines to the console and optional rotating
    files to disk. The function is idempotent per name.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)

    console = RichHandler(rich_tracebacks=True, show_path=False)
    console.setLevel(level)
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3)
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
