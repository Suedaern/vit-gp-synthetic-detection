"""Structured logging: human-readable console output plus optional JSON-lines files.

All vitgp loggers live under the ``vitgp`` namespace. ``configure_logging``
replaces only handlers it installed itself, so it is safe to call repeatedly.
Nothing here logs environment variables; callers must not pass secrets in
messages or ``extra`` fields.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_LOGGER_NAME = "vitgp"
_HANDLER_MARK = "_vitgp_handler"

# Attributes present on every LogRecord; everything else came from ``extra=``.
_STANDARD_ATTRS = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",
}


class JsonLinesFormatter(logging.Formatter):
    """Format records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _STANDARD_ATTRS or key.startswith("_"):
                continue
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                value = repr(value)
            payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _mark(handler: logging.Handler) -> logging.Handler:
    setattr(handler, _HANDLER_MARK, True)
    return handler


def _level(level: str) -> int:
    numeric = logging.getLevelName(level.upper())
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level: {level!r}")
    return numeric


def configure_logging(level: str = "INFO", json_path: str | Path | None = None) -> logging.Logger:
    """Configure the ``vitgp`` logger.

    Filtering happens per handler, not on the logger: the logger passes every
    record so that a run's JSON log (see :func:`add_json_file_handler`) can
    record INFO events even when the console only shows warnings.

    Args:
        level: console (and ``json_path`` file) verbosity: DEBUG, INFO, WARNING, ERROR.
        json_path: optional JSON-lines log file (UTF-8, appended).

    Returns:
        The configured ``vitgp`` root logger.
    """
    numeric = _level(level)
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    for handler in [h for h in logger.handlers if getattr(h, _HANDLER_MARK, False)]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console = _mark(logging.StreamHandler(sys.stderr))
    console.setLevel(numeric)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    logger.addHandler(console)

    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = _mark(logging.FileHandler(path, encoding="utf-8"))
        file_handler.setLevel(numeric)
        file_handler.setFormatter(JsonLinesFormatter())
        logger.addHandler(file_handler)
    return logger


def add_json_file_handler(path: str | Path, level: int = logging.INFO) -> logging.Handler:
    """Attach a JSON-lines file handler to the ``vitgp`` logger and return it.

    If the logger has not been configured yet, it is set to pass all records.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    if logger.level == logging.NOTSET or logger.level > level:
        logger.setLevel(level)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = _mark(logging.FileHandler(path, encoding="utf-8"))
    handler.setLevel(level)
    handler.setFormatter(JsonLinesFormatter())
    logging.getLogger(ROOT_LOGGER_NAME).addHandler(handler)
    return handler


def remove_handler(handler: logging.Handler) -> None:
    """Detach and close a handler previously returned by :func:`add_json_file_handler`."""
    logging.getLogger(ROOT_LOGGER_NAME).removeHandler(handler)
    handler.close()
