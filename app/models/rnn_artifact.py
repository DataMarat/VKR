"""RNN model artifact: save/load utilities.

Artifact contains:
- model state_dict
- training/inference metadata (window_size, horizon, etc.)
- validation metrics in price space for traceability
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from app.models.rnn import RNNRegressor

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def _ensure_torch() -> None:
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")


def artifacts_root(project_root: Optional[Path] = None) -> Path:
    if project_root is None:
        # ml/app/models/rnn_artifact.py -> parents[2] == ml/
        project_root = Path(__file__).resolve().parents[2]
    return project_root / "artifacts" / "models"


def artifact_dir(*, ticker: str, model_version: str, project_root: Optional[Path] = None) -> Path:
    return artifacts_root(project_root) / ticker.upper() / model_version


def find_latest_artifact_dir(*, ticker: str, project_root: Optional[Path] = None) -> Optional[Path]:
    root = artifacts_root(project_root) / ticker.upper()
    if not root.exists():
        return None

    best: Optional[tuple[str, Path]] = None
    for d in root.iterdir():
        if not d.is_dir():
            continue
        meta_path = d / "meta.json"
        created_at = ""
        if meta_path.exists():
            try:
                created_at = str(json.loads(meta_path.read_text(encoding="utf-8")).get("created_at") or "")
            except Exception:
                created_at = ""
        key = created_at if created_at else str(d.stat().st_mtime_ns)
        if best is None or key > best[0]:
            best = (key, d)
    return best[1] if best else None


def save_artifact(*, out_dir: Path, model: "torch.nn.Module", meta: Dict[str, Any]) -> None:
    _ensure_torch()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), str(out_dir / "model.pt"))


def load_artifact(*, art_dir: Path) -> tuple[RNNRegressor, Dict[str, Any]]:
    _ensure_torch()
    meta_path = art_dir / "meta.json"
    model_path = art_dir / "model.pt"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found: {meta_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"model.pt not found: {model_path}")

    meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

    model = RNNRegressor(
        input_size=1,
        hidden_size=int(meta["hidden_size"]),
        horizon=int(meta["horizon_days"]),
        rnn_type=str(meta.get("architecture", "gru")),
        dropout=float(meta.get("dropout", 0.0)),
    )

    try:
        state = torch.load(str(model_path), map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(str(model_path), map_location="cpu")

    if not isinstance(state, dict):
        raise ValueError("Invalid model.pt payload (expected state_dict dict)")

    model.load_state_dict(state)
    model.eval()
    return model, meta


def build_meta(
    *,
    model_version: str,
    architecture: str,
    hidden_size: int,
    horizon_days: int,
    window_size: int,
    dropout: float,
    date_from: str,
    date_to: str,
    metrics: Dict[str, float],
    target_space: str = "price",
    feature_mean: float | None = None,
    feature_std: float | None = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "model_version": model_version,
        "model_type": "nn",
        "architecture": architecture,
        "hidden_size": hidden_size,
        "horizon_days": horizon_days,
        "window_size": window_size,
        "dataset": {
            "date_from": date_from,
            "date_to": date_to,
        },
        "metrics": metrics,
        "dropout": dropout,
        "target_space": target_space,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if feature_mean is not None:
        meta["feature_mean"] = float(feature_mean)

    if feature_std is not None:
        meta["feature_std"] = float(feature_std)

    return meta
