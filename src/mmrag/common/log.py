"""Logging setup: console plus an optional log file under logs/."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: int = logging.INFO, logfile: Path | None = None) -> logging.Logger:
    """Configure the root logger once; add a file handler if `logfile` is given."""
    root = logging.getLogger()
    if not any(getattr(h, "_mmrag_console", False) for h in root.handlers):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(logging.Formatter(FMT, DATEFMT))
        console._mmrag_console = True  # type: ignore[attr-defined]
        root.addHandler(console)
    root.setLevel(level)
    if logfile is not None:
        add_file_handler(logfile, level)
    # Third-party chatter.
    for noisy in ("httpx", "urllib3", "PIL", "matplotlib", "filelock", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return root


def add_file_handler(logfile: Path, level: int = logging.INFO) -> logging.Handler:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(logfile, encoding="utf-8")
    handler.setFormatter(logging.Formatter(FMT, DATEFMT))
    handler.setLevel(level)
    logging.getLogger().addHandler(handler)
    return handler


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
