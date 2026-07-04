"""Structured logging configuration using structlog with JSON output.

Configures structlog with JSON rendering, stdlib logging integration,
and environment-based log level control via LOG_LEVEL.
"""

import logging
import os
import sys

import structlog
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Read log level from environment, default to INFO
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


def setup_logging() -> None:
    """Configure structlog with JSON output and stdlib logging integration.

    Processors:
        - add_log_level: Adds log level string to each event
        - TimeStamper(fmt="iso"): Adds ISO-8601 timestamp
        - StackInfoRenderer: Renders stack info if present
        - format_exc_info: Formats exception info for JSON output
        - JSONRenderer: Serializes the final event dict as JSON
    """
    # Configure structlog processors
    shared_processors: list[structlog.types.Processor] = [
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    # Configure structlog
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure stdlib logging to route through structlog
    # This ensures third-party libraries using stdlib logging also produce JSON
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, LOG_LEVEL, logging.INFO),
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Get a structlog logger instance.

    Args:
        name: Optional logger name (typically __name__ of the calling module).
              If not provided, structlog uses the calling module automatically.

    Returns:
        A bound structlog logger with JSON output and configured processors.

    Usage:
        from app.logging_config import get_logger

        logger = get_logger(__name__)
        logger.info("request_received", path="/chat", method="POST")
        logger.warning("llm_fallback", primary="groq", fallback="gemini")
        logger.error("llm_failure", error="Both providers unavailable")
    """
    if name:
        return structlog.get_logger(name)
    return structlog.get_logger()


# Run setup on module import so logging is configured as early as possible
setup_logging()
