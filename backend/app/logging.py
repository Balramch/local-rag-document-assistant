"""Structured JSON logging with correlation IDs.

Replaces ad-hoc ``print()`` calls with proper structured logging so that
local development and production both emit machine-parseable log lines.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid
from typing import Any

# Correlation ID is propagated across the request lifecycle via a context var
# so that every log line emitted during a request carries the same ID.
correlation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "correlation_id", default=None
)


def get_correlation_id() -> str | None:
    """Return the correlation ID for the current context (if any)."""
    return correlation_id.get()


def set_correlation_id(cid: str | None) -> None:
    """Set the correlation ID for the current context."""
    correlation_id.set(cid)


class CorrelationIdFilter(logging.Filter):
    """Inject ``correlation_id`` into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = get_correlation_id() or "-"
        return True


class JsonFormatter(logging.Formatter):
    """Emit log records as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        import json

        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, "correlation_id", "-"),
        }

        # Include optional extras when present.
        for key in (
            "user_id",
            "path",
            "method",
            "status_code",
            "duration_ms",
            "error",
        ):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value

        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger to emit structured JSON to stdout."""

    root = logging.getLogger()
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(CorrelationIdFilter())

    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Silence noisy third-party loggers.
    for noisy in ("uvicorn.access", "uvicorn.error", "chromadb", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger("local-rag").info(
        "Structured logging initialised", extra={"level": "INFO"}
    )


def get_logger(name: str) -> logging.Logger:
    """Return a logger for the given module name."""
    return logging.getLogger(f"local-rag.{name}")
