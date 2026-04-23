"""
Dev-only script to build supervised dataset from Engine candles.

Run in Docker:
  docker compose exec ml python scripts/build_dataset.py \
    --ticker SBER --from 2020-01-02 --to 2020-01-09 --window 3 --horizon 1 --out /app/tmp/dataset.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

# Ensure /app is on PYTHONPATH when running as a script from /app/scripts
_APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_APP_ROOT))

from app.dataset import build_windows, fetch_candle_closes, save_dataset_csv  # noqa: E402
from app.logging_setup import configure_logging  # noqa: E402

configure_logging()
logger = logging.getLogger(__name__)


def _parse_date(value: str) -> date:
    """Parse ISO date string YYYY-MM-DD to date."""
    return date.fromisoformat(value)


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Build supervised dataset from Engine candles (dev-only).")
    parser.add_argument("--ticker", required=True, type=str)
    parser.add_argument("--from", dest="date_from", required=True, type=_parse_date)
    parser.add_argument("--to", dest="date_to", required=True, type=_parse_date)
    parser.add_argument("--window", dest="window_size", required=True, type=int)
    parser.add_argument("--horizon", dest="horizon", required=True, type=int)
    parser.add_argument("--out", dest="out_path", required=True, type=Path)

    args = parser.parse_args()

    closes = fetch_candle_closes(ticker=args.ticker, date_from=args.date_from, date_to=args.date_to)
    dataset = build_windows(values=closes, window_size=args.window_size, horizon=args.horizon)
    save_dataset_csv(dataset=dataset, out_path=args.out_path)

    logger.info(
        "build_dataset_done",
        extra={"ticker": args.ticker, "out": str(args.out_path), "samples": len(dataset.x)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
