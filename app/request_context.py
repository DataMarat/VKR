"""
Request-scoped context variables.
"""

import contextvars

_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id",
    default="unknown",
)


def set_request_id(value: str) -> None:
    """Set request id for current context."""
    _request_id.set(value)


def get_request_id() -> str:
    """Get request id for current context."""
    return _request_id.get()
