"""
API-key authentication for public ML endpoints.
"""

from __future__ import annotations

import os

from fastapi import Depends, HTTPException, Security, status
from fastapi.security.api_key import APIKeyHeader

API_KEY_HEADER_NAME = "X-API-Key"

_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    auto_error=False,
)


def require_api_key(api_key: str | None = Security(_api_key_header)) -> None:
    """Validate API key for public endpoints."""
    expected_key = os.getenv("ML_API_KEY")

    if not expected_key:
        # Misconfiguration is a server error
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key is required for this endpoint",
        )

    if api_key is None or api_key != expected_key:
        # 401 is correct for missing/invalid credentials
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "API-Key"},
        )
