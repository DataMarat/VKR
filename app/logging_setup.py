"""
Unified structured logging setup.

Contract (mandatory fields):
- ts (UTC ISO-8601 with milliseconds, suffix Z)
- level
- service
- env
- logger
- msg
- request_id

Env:
- SERVICE_NAME (fallback: passed cfg.service)
- APP_ENV (default: local)
- LOG_LEVEL (default: INFO)
- LOG_FORMAT (json|kv|text) (default: json)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def set_request_id(value: str) -> None:
    _request_id_ctx.set(value or "-")


def get_request_id() -> str:
    return _request_id_ctx.get()


def _utc_ts_ms() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@dataclass(frozen=True)
class LoggingConfig:
    service: str
    env: str = "local"
    level: str = "INFO"
    fmt: str = "json"  # json|kv|text

    @staticmethod
    def from_env(default_service: str) -> "LoggingConfig":
        return LoggingConfig(
            service=os.getenv("SERVICE_NAME", default_service),
            env=os.getenv("APP_ENV", "local"),
            level=os.getenv("LOG_LEVEL", "INFO"),
            fmt=os.getenv("LOG_FORMAT", "json"),
        )


class _InjectFilter(logging.Filter):
    def __init__(self, cfg: LoggingConfig) -> None:
        super().__init__()
        self._cfg = cfg

    def filter(self, record: logging.LogRecord) -> bool:
        # Make fields always present for formatters that rely on them
        setattr(record, "service", getattr(record, "service", self._cfg.service))
        setattr(record, "env", getattr(record, "env", self._cfg.env))
        setattr(record, "request_id", getattr(record, "request_id", get_request_id()))
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        payload: dict[str, Any] = {
            "ts": _utc_ts_ms(),
            "level": record.levelname,
            "service": getattr(record, "service", "-"),
            "env": getattr(record, "env", "-"),
            "request_id": getattr(record, "request_id", "-"),
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Optional structured context: logger.info("...", extra={"context": {...}})
        ctx = getattr(record, "context", None)
        if isinstance(ctx, Mapping):
            payload.update(dict(ctx))

        # Optional event id: logger.info("...", extra={"event": "fetch_start"})
        event = getattr(record, "event", None)
        if isinstance(event, str) and event:
            payload["event"] = event

        if record.exc_info:
            exc_type = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
            exc_val = record.exc_info[1]
            payload["error.type"] = exc_type
            payload["error.message"] = str(exc_val) if exc_val else ""
            payload["error.stack"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


class KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        ts = _utc_ts_ms()
        return (
            f"ts={ts} level={record.levelname} service={getattr(record, 'service', '-')}"
            f" env={getattr(record, 'env', '-')} logger={record.name}"
            f" request_id={getattr(record, 'request_id', '-')}"
            f" msg={record.getMessage()}"
        )


def configure_logging(cfg: LoggingConfig) -> None:
    level = cfg.level.upper()
    root = logging.getLogger()
    root.setLevel(level)

    # Replace handlers to avoid duplicates under uvicorn/gunicorn.
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    fmt = cfg.fmt.lower().strip()
    if fmt == "text":
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    elif fmt == "kv":
        handler.setFormatter(KeyValueFormatter())
    else:
        handler.setFormatter(JsonFormatter())

    handler.addFilter(_InjectFilter(cfg))
    root.addHandler(handler)

    # Unify uvicorn loggers: propagate to root (single handler/single format)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
        lg.setLevel(level)

    # Reduce noise from HTTP clients
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
