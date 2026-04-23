"""
Request context middleware.

Responsibilities:
- Ensure every request has a correlation id (X-Request-Id).
- Store request_id in ContextVar for structured logging.
- Echo X-Request-Id in the response.
- Provide simple request duration header for debugging (X-Response-Time-ms).
"""

from __future__ import annotations

import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.logging_setup import set_request_id


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach request_id to context and return it in response headers."""

    async def dispatch(self, request: Request, call_next):
        # Preferred header (platform standard)
        request_id = request.headers.get("X-Request-Id")

        # Optional legacy fallback (accepted inbound only)
        if not request_id:
            request_id = request.headers.get("X-Correlation-Id")

        # Backward-compatibility for some clients (accept, but do not emit)
        if not request_id:
            request_id = request.headers.get("X-Request-ID") or request.headers.get("X-Correlation-ID")

        if not request_id:
            request_id = str(uuid.uuid4())

        set_request_id(request_id)

        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            set_request_id("-")

        duration_ms = int((time.perf_counter() - start) * 1000)

        # Always emit standard header (single standard across platform)
        response.headers["X-Request-Id"] = request_id
        response.headers["X-Response-Time-ms"] = str(duration_ms)

        return response
