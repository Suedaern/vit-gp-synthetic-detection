"""Structured logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from vitgp.utils.log import (
    ROOT_LOGGER_NAME,
    add_json_file_handler,
    configure_logging,
    remove_handler,
)


@pytest.fixture(autouse=True)
def _reset_logging():
    yield
    configure_logging("WARNING")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_json_file_records(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "run.jsonl"
    configure_logging("INFO", json_path=log_path)
    log = logging.getLogger("vitgp.test")
    log.debug("hidden")
    log.info("hello %s", "world", extra={"run_id": "r1", "count": 3, "obj": object()})
    records = _read_jsonl(log_path)
    assert len(records) == 1
    record = records[0]
    assert record["message"] == "hello world"
    assert record["level"] == "INFO"
    assert record["logger"] == "vitgp.test"
    assert record["run_id"] == "r1"
    assert record["count"] == 3
    assert record["obj"].startswith("<object object")
    assert record["ts"].endswith("+00:00")


def test_exception_is_serialised(tmp_path: Path) -> None:
    log_path = tmp_path / "e.jsonl"
    configure_logging("INFO", json_path=log_path)
    try:
        raise ValueError("bad value")
    except ValueError:
        logging.getLogger("vitgp.test").exception("failed")
    record = _read_jsonl(log_path)[0]
    assert "ValueError: bad value" in record["exception"]


def test_reconfigure_does_not_duplicate_handlers() -> None:
    configure_logging("INFO")
    configure_logging("WARNING")
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    ours = [h for h in logger.handlers if getattr(h, "_vitgp_handler", False)]
    assert len(ours) == 1  # pytest may attach its own capture handlers; only ours count
    assert ours[0].level == logging.WARNING
    assert logger.propagate is False


def test_console_level_does_not_filter_run_log(tmp_path: Path, capsys) -> None:
    configure_logging("WARNING")
    handler = add_json_file_handler(tmp_path / "run.jsonl")
    logging.getLogger("vitgp.x").info("info event")
    remove_handler(handler)
    assert "info event" not in capsys.readouterr().err
    assert [r["message"] for r in _read_jsonl(tmp_path / "run.jsonl")] == ["info event"]


def test_console_output_goes_to_stderr(capsys) -> None:
    configure_logging("INFO")
    logging.getLogger("vitgp.test").info("to stderr")
    captured = capsys.readouterr()
    assert "to stderr" in captured.err
    assert captured.out == ""


def test_invalid_level() -> None:
    with pytest.raises(ValueError, match="unknown log level"):
        configure_logging("LOUD")


def test_add_and_remove_file_handler(tmp_path: Path) -> None:
    configure_logging("DEBUG")
    handler = add_json_file_handler(tmp_path / "h.jsonl")
    logging.getLogger("vitgp.x").info("captured")
    remove_handler(handler)
    logging.getLogger("vitgp.x").info("not captured")
    messages = [r["message"] for r in _read_jsonl(tmp_path / "h.jsonl")]
    assert messages == ["captured"]
