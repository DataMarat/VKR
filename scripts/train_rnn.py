"""
Dev-only script to train GRU model from Engine candles and save an artifact.

Run in Docker:
  docker compose exec ml python /app/scripts/train_rnn.py \
    --ticker SBER --from 2020-01-02 --to 2020-02-01 \
    --window 20 --horizon 3 \
    --epochs 20 --hidden 32 --layers 1 --dropout 0.0 \
    --out /app/tmp/nn_artifacts/gru_SBER_w20_h3.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Tuple

# Ensure /app is on PYTHONPATH when running as a script from /app/scripts
_APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_APP_ROOT))

from app.dataset import build_windows, fetch_candle_closes  # noqa: E402
from app.logging_setup import configure_logging  # noqa: E402
from app.models.rnn import GRUTrainingConfig, train_gru_regressor  # noqa: E402
from app.models.rnn_artifact import RnnArtifact, save_gru_artifact  # noqa: E402

configure_logging()
logger = logging.getLogger(__name__)


try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


@dataclass(frozen=True)
class _Split:
    x_train: list[list[float]]
    y_train: list[list[float]]
    x_val: list[list[float]]
    y_val: list[list[float]]


def _parse_date(value: str) -> date:
    """Parse ISO date string YYYY-MM-DD to date."""
    return date.fromisoformat(value)


def _time_split(
    x: list[list[float]],
    y: list[list[float]],
    train_ratio: float,
) -> _Split:
    """Time-aware split (no shuffle)."""
    if not x or not y:
        raise ValueError("Empty dataset")
    if len(x) != len(y):
        raise ValueError("x/y length mismatch")
    if not (0.1 <= train_ratio <= 0.95):
        raise ValueError("train_ratio must be in [0.1, 0.95]")

    n = len(x)
    cut = max(1, int(n * train_ratio))
    cut = min(cut, n - 1)  # ensure at least 1 sample for val
    return _Split(x_train=x[:cut], y_train=y[:cut], x_val=x[cut:], y_val=y[cut:])


def _to_tensors(
    split: _Split,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Convert split lists to torch tensors with correct shapes."""
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")

    x_train = torch.tensor(split.x_train, dtype=torch.float32).unsqueeze(-1)  # (N, window, 1)
    y_train = torch.tensor(split.y_train, dtype=torch.float32)  # (N, horizon)
    x_val = torch.tensor(split.x_val, dtype=torch.float32).unsqueeze(-1)
    y_val = torch.tensor(split.y_val, dtype=torch.float32)
    return x_train, y_train, x_val, y_val


def _ensure_min_values(
    *,
    ticker: str,
    asset_type: str,
    exchange: str,
    currency: str,
    date_from: date,
    date_to: date,
    required_min: int,
    max_attempts: int,
    step_days: int,
) -> Tuple[list[float], date]:
    """Fetch closes ensuring at least required_min values by extending date_from backwards.

    Returns:
        (closes, effective_date_from)
    """
    effective_from = date_from
    closes = fetch_candle_closes(
        ticker=ticker,
        asset_type=asset_type,
        exchange=exchange,
        currency=currency,
        date_from=effective_from,
        date_to=date_to,
    )

    attempt = 0
    while len(closes) < required_min and attempt < max_attempts:
        attempt += 1
        logger.warning(
            "event=nn_train_data_insufficient component=ml_train model_type=gru ticker=%s from=%s to=%s count=%s required_min=%s attempt=%s max_attempts=%s step_days=%s",
            ticker,
            str(effective_from),
            str(date_to),
            len(closes),
            required_min,
            attempt,
            max_attempts,
            step_days,
        )
        effective_from = effective_from - timedelta(days=step_days)
        closes = fetch_candle_closes(
            ticker=ticker,
            asset_type=asset_type,
            exchange=exchange,
            currency=currency,
            date_from=effective_from,
            date_to=date_to,
        )

        logger.info(
            "event=nn_train_data_refetch component=ml_train model_type=gru ticker=%s from=%s to=%s count=%s required_min=%s",
            ticker,
            str(effective_from),
            str(date_to),
            len(closes),
            required_min,
        )

    return closes, effective_from


def _adjust_window_size(
    *,
    requested_window: int,
    horizon: int,
    values_count: int,
) -> int:
    """Adjust window size to fit available data while preserving horizon.

    We require at least 2 supervised samples to allow time-split into train/val:
      samples = values_count - (window + horizon) + 1
      samples >= 2  -> values_count >= window + horizon + 1

    Returns:
        Effective window size (>=1).

    Raises:
        ValueError: if even window=1 cannot produce enough samples.
    """
    if requested_window < 1:
        raise ValueError("window_size must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    max_window = values_count - horizon - 1  # ensures >=2 samples
    if max_window < 1:
        raise ValueError(
            f"Not enough values to train with horizon={horizon}: count={values_count} required_min={horizon + 2}"
        )

    return min(requested_window, max_window)


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Train GRU model from Marketdata candles and save artifact (dev-only)."
    )
    parser.add_argument("--ticker", required=True, type=str)
    parser.add_argument("--asset-type", dest="asset_type", default="stocks", type=str)
    parser.add_argument("--exchange", dest="exchange", default="moex", type=str)
    parser.add_argument("--currency", dest="currency", default="RUB", type=str)
    parser.add_argument("--from", dest="date_from", required=True, type=_parse_date)
    parser.add_argument("--to", dest="date_to", required=True, type=_parse_date)

    parser.add_argument("--window", dest="window_size", required=True, type=int)
    parser.add_argument("--horizon", dest="horizon", required=True, type=int)

    parser.add_argument("--epochs", dest="epochs", default=20, type=int)
    parser.add_argument("--batch", dest="batch_size", default=32, type=int)
    parser.add_argument("--lr", dest="lr", default=1e-3, type=float)

    parser.add_argument("--hidden", dest="hidden_size", default=32, type=int)
    parser.add_argument("--layers", dest="num_layers", default=1, type=int)
    parser.add_argument("--dropout", dest="dropout", default=0.0, type=float)

    parser.add_argument("--train-ratio", dest="train_ratio", default=0.8, type=float)
    parser.add_argument("--out", dest="out_path", required=True, type=Path)

    # Robustness knobs (Week 6-friendly defaults)
    parser.add_argument("--extend-attempts", dest="extend_attempts", default=6, type=int)
    parser.add_argument("--extend-step-days", dest="extend_step_days", default=30, type=int)

    args = parser.parse_args()

    if _TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")

    required_min = args.window_size + args.horizon

    closes, effective_from = _ensure_min_values(
        ticker=args.ticker,
        asset_type=args.asset_type,
        exchange=args.exchange,
        currency=args.currency,
        date_from=args.date_from,
        date_to=args.date_to,
        required_min=required_min,
        max_attempts=int(args.extend_attempts),
        step_days=int(args.extend_step_days),
    )

    # If data is still insufficient, attempt to reduce window size while keeping horizon.
    try:
        effective_window = _adjust_window_size(
            requested_window=int(args.window_size),
            horizon=int(args.horizon),
            values_count=len(closes),
        )
    except ValueError as exc:
        logger.error(
            "event=nn_train_data_unavailable component=ml_train model_type=gru ticker=%s from=%s to=%s count=%s required_min=%s",
            args.ticker,
            str(effective_from),
            str(args.date_to),
            len(closes),
            required_min,
        )
        raise SystemExit(str(exc)) from exc

    if effective_window != int(args.window_size):
        logger.warning(
            "event=nn_train_window_adjusted component=ml_train model_type=gru ticker=%s requested_window=%s effective_window=%s horizon=%s values_count=%s",
            args.ticker,
            int(args.window_size),
            effective_window,
            int(args.horizon),
            len(closes),
        )

    dataset = build_windows(values=closes, window_size=effective_window, horizon=args.horizon)

    # if len(closes) < required_min:
    #     logger.error(
    #         "event=nn_train_data_unavailable component=ml_train model_type=gru ticker=%s from=%s to=%s count=%s required_min=%s",
    #         args.ticker,
    #         str(effective_from),
    #         str(args.date_to),
    #         len(closes),
    #         required_min,
    #     )
    #     raise SystemExit(
    #         f"Not enough close values after extending range: count={len(closes)} required_min={required_min}. "
    #         f"Try larger --to or smaller --window/--horizon."
    #     )

    split = _time_split(dataset.x, dataset.y, train_ratio=args.train_ratio)
    x_train, y_train, x_val, y_val = _to_tensors(split)

    cfg = GRUTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device="cpu",
    )

    logger.info(
        "event=nn_train_cli_start component=ml_train model_type=gru ticker=%s from=%s to=%s effective_from=%s window=%s horizon=%s samples=%s train_samples=%s val_samples=%s",
        args.ticker,
        str(args.date_from),
        str(args.date_to),
        str(effective_from),
        effective_window,
        args.horizon,
        len(dataset.x),
        len(split.x_train),
        len(split.x_val),
    )

    model, metrics = train_gru_regressor(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        horizon=args.horizon,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        config=cfg,
    )

    final = metrics[-1]
    meta = RnnArtifact(
        model_type="gru",
        ticker=args.ticker,
        date_from=str(effective_from),
        date_to=str(args.date_to),
        window_size=effective_window,
        horizon=args.horizon,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=float(args.dropout),
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        val_mae=float(final.val_mae),
        val_mse=float(final.val_mse),
    )

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    save_gru_artifact(out_path=args.out_path, model_state_dict=model.state_dict(), meta=meta)

    logger.info(
        "event=nn_train_cli_done component=ml_train model_type=gru ticker=%s path=%s val_mae=%.6f val_mse=%.6f",
        args.ticker,
        str(args.out_path),
        final.val_mae,
        final.val_mse,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
