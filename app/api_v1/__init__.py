"""Public API v1 routers for the ML service."""

from app.api_v1.predict import router as predict_router

__all__ = ["predict_router"]
