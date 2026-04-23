"""Database helpers for the ML service. (DEPRECATED)

This module provides a small, dependency-free wrapper around psycopg
to access TimescaleDB (PostgreSQL) for reading candles and persisting
forecast runs/points.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import psycopg


@dataclass(frozen=True)
class DbConfig:
    """Database configuration."""

    database_url: str


def get_db_config() -> DbConfig:
    """Load DB configuration from environment."""
    database_url = os.getenv("ML_DATABASE_URL")
    if not database_url:
        raise RuntimeError("ML_DATABASE_URL is not set")
    return DbConfig(database_url=database_url)


def connect() -> psycopg.Connection:
    """Create a new database connection.

    Returns:
        psycopg.Connection: connection with autocommit disabled.
    """
    cfg = get_db_config()
    return psycopg.connect(cfg.database_url)
