"""
Internal API key authentication for premium/internal endpoints.

Best-practice:
- Internal endpoints are not registered by default (ENABLE_INTERNAL_API=false).
- If enabled (dev/premium), they still require INTERNAL_API_KEY.
- On auth failure, return 404 to avoid disclosing endpoint existence.
"""

from __future__ import annotations

import os

from fastapi import HTTPException, Security, status
from fastapi.security.api_key import APIKeyHeader

_INTERNAL_KEY_HEADER = APIKeyHeader(name="X-Internal-Token", auto_error=False)


def require_internal_key(token: str | None = Security(_INTERNAL_KEY_HEADER)) -> None:
    """Validate internal API key."""
    expected = os.getenv("INTERNAL_API_KEY")
    if not expected:
        # If internal endpoints are enabled, missing key is misconfiguration.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="INTERNAL_API_KEY is not configured",
        )

    if token is None or token != expected:
        # Hide internal endpoints behind 404 (do not reveal they exist).
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Not Found",
        )
