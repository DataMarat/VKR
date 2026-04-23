"""Application configuration.

This service fetches candles from the marketdata service via HTTP (public read API).

Important:
- Do not connect to TimescaleDB directly.
- Use a docker-network URL for inter-service calls (e.g. http://marketdata:8002),
  not host-mapped ports like localhost:18003 (those work only from the host).

Principles:
- vendor-neutral naming
- config via environment variables (12-factor)
- no hardcoded inter-service URLs in code
- pydantic v2 + pydantic-settings

"""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # In containers, env must be injected by compose/k8s; do not auto-load .env here.
    model_config = SettingsConfigDict(
        env_file=None,
        extra="ignore",
        case_sensitive=False
    )

    baseline_model_version: str = Field(
        default="baseline-v1",
        validation_alias="BASELINE_MODEL_VERSION",
    )
    # ---- Reproducibility ----
    # Single global seed used across the service and offline pipelines.
    # Keep NN_SEED for backward compatibility with existing env files.
    global_seed: int = Field(default=42, alias="GLOBAL_SEED")

    # ---- NN model ----
    nn_rnn_type: str = Field(default="gru", alias="NN_RNN_TYPE")
    nn_hidden_size: int = Field(default=64, alias="NN_HIDDEN_SIZE")
    nn_window_size: int = Field(default=60, alias="NN_WINDOW_SIZE")
    nn_dropout: float = Field(default=0.0, alias="NN_DROPOUT")
    nn_max_epochs: int = Field(default=50, alias="NN_MAX_EPOCHS")
    nn_batch_size: int = Field(default=32, alias="NN_BATCH_SIZE")
    nn_lr: float = Field(default=1e-3, alias="NN_LR")
    nn_early_stopping_patience: int = Field(default=5, alias="NN_EARLY_STOPPING_PATIENCE")

    # Deprecated: use GLOBAL_SEED instead (kept for compatibility).
    nn_seed: int = Field(default=42, alias="NN_SEED")

    # ---- identity / runtime ----
    service_name: str = Field(default="ml", alias="SERVICE_NAME")
    app_env: str = Field(default="local", alias="APP_ENV")

    # ---- logging ----
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: Literal["json", "text"] = Field(default="json", alias="LOG_FORMAT")
    request_id_header: str = Field(default="X-Request-Id", alias="REQUEST_ID_HEADER")

    # ---- outbound HTTP defaults ----
    http_timeout_seconds: int = Field(default=20, alias="HTTP_TIMEOUT_SECONDS")

    # ---- marketdata dependency (read API) ----
    # Required: URL must come from env/compose.
    marketdata_base_url: str = Field(
        ...,
        alias="MARKETDATA_BASE_URL",
        description="Base URL of marketdata service (container-to-container URL).",
    )
    marketdata_history_from_date: date = Field(
        default=date(1800, 1, 1),
        alias="MARKETDATA_HISTORY_FROM_DATE",
        description="Earliest date for candle history fetching (model decides required lookback).",
    )
    marketdata_ingest_api_key: Optional[str] = Field(
        default=None,
        alias="MARKETDATA_INGEST_API_KEY",
        description="Optional key for marketdata ingest endpoints (not required for read API).",
    )
    marketdata_timeout_seconds: int = Field(default=20, alias="MARKETDATA_TIMEOUT_SECONDS")

    # ---- optional proxy visibility (best practice: rely on standard env vars) ----
    https_proxy: Optional[str] = Field(default=None, alias="HTTPS_PROXY")
    http_proxy: Optional[str] = Field(default=None, alias="HTTP_PROXY")
    no_proxy: Optional[str] = Field(default=None, alias="NO_PROXY")


settings = Settings()

# ---- local filesystem paths (project-root relative) ----
# NOTE: these constants are intended for pipelines/artifacts only.
# They MUST NOT affect the public API.
# ml/app/config.py -> parents[1] == ml/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
WALK_FORWARD_DIR = ARTIFACTS_DIR / "walk_forward"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
TABLES_DIR = ARTIFACTS_DIR / "tables"
FIGURES_DIR = ARTIFACTS_DIR / "figures"