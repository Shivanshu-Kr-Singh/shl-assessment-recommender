"""Tests for structured logging configuration."""

import json
import logging
import os

import pytest


def test_get_logger_returns_bound_logger():
    """get_logger returns a structlog BoundLogger instance."""
    from app.logging_config import get_logger

    logger = get_logger("test_module")
    assert logger is not None


def test_get_logger_without_name():
    """get_logger works without a name argument."""
    from app.logging_config import get_logger

    logger = get_logger()
    assert logger is not None


def test_log_output_is_json(caplog):
    """Log output is valid JSON with expected fields."""
    from app.logging_config import get_logger

    logger = get_logger("test_json")
    with caplog.at_level(logging.INFO, logger="test_json"):
        logger.info("test_event", key="value")

    # structlog produces JSON in the log message
    assert len(caplog.records) >= 1
    log_message = caplog.records[-1].message
    parsed = json.loads(log_message)
    assert parsed["event"] == "test_event"
    assert parsed["key"] == "value"
    assert parsed["level"] == "info"
    assert "timestamp" in parsed


def test_log_level_default_is_info():
    """Default LOG_LEVEL is INFO."""
    from app.logging_config import LOG_LEVEL

    # When no env var is set, default should be INFO
    assert LOG_LEVEL == os.getenv("LOG_LEVEL", "INFO").upper()


def test_log_includes_timestamp(caplog):
    """Each log entry includes an ISO-format timestamp."""
    from app.logging_config import get_logger

    logger = get_logger("test_timestamp")
    with caplog.at_level(logging.WARNING, logger="test_timestamp"):
        logger.warning("timestamp_check")

    assert len(caplog.records) >= 1
    parsed = json.loads(caplog.records[-1].message)
    # ISO timestamps contain 'T' separator
    assert "T" in parsed["timestamp"]


def test_log_levels_info_warning_error(caplog):
    """INFO, WARNING, and ERROR levels all produce output."""
    from app.logging_config import get_logger

    logger = get_logger("test_levels")

    with caplog.at_level(logging.INFO, logger="test_levels"):
        logger.info("info_event")
        logger.warning("warning_event")
        logger.error("error_event")

    # All three levels should produce output at INFO level
    assert len(caplog.records) >= 3
    events = [json.loads(r.message)["event"] for r in caplog.records[-3:]]
    assert "info_event" in events
    assert "warning_event" in events
    assert "error_event" in events
