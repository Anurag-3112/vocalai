"""Structured JSON logging with sensitive-identifier masking."""

import json
import logging
from datetime import UTC, datetime

from vocalai.evaluators.base import mask_sensitive_text


class _JsonLogFormatter(logging.Formatter):
    _STANDARD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": mask_sensitive_text(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key in self._STANDARD_ATTRS or key.startswith("_"):
                continue
            payload[key] = mask_log_payload(value)
        if record.exc_info:
            payload["exception"] = mask_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def mask_log_payload(value: object) -> object:
    """Recursively mask digit sequences inside structured log extras."""
    if isinstance(value, str):
        return mask_sensitive_text(value)
    if isinstance(value, dict):
        return {str(k): mask_log_payload(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [mask_log_payload(item) for item in value]
    return value


def configure_structured_logging(level: str = "INFO") -> None:
    """Configure root VocalAi logger with masked JSON formatting."""
    root = logging.getLogger("vocalai")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        root.addHandler(handler)
    root.propagate = False
