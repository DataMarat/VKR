from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from uuid import uuid4

from app.config import settings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--exchange", default="moex")
    ap.add_argument("--asset-type", default="stocks")
    ap.add_argument("--currency", default="RUB")
    ap.add_argument("--date-from", required=True)
    ap.add_argument("--date-to", required=True)
    ap.add_argument("--horizon-days", type=int, required=True)
    ap.add_argument("--baseline-method", choices=["naive", "moving_average"], required=True)
    ap.add_argument("--ma-window", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(settings.global_seed)

    run_id = str(uuid4())
    config = {
        "run_id": run_id,
        "asset": {
            "exchange": args.exchange,
            "asset_type": args.asset_type,
            "ticker": args.ticker,
            "currency": args.currency,
        },
        "dataset": {
            "date_from": args.date_from,
            "date_to": args.date_to,
            "horizon_days": args.horizon_days,
            "split": {"train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15},
        },
        "model": {
            "kind": "baseline",
            "method": args.baseline_method,
            "params": {"ma_window": args.ma_window} if args.baseline_method == "moving_average" else {},
        },
        "seed": args.seed,
    }

    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = out_dir / "report.json"
    cmd = [
        "python",
        "-m",
        "app.pipelines.evaluate",
        "--ticker",
        args.ticker,
        "--exchange",
        args.exchange,
        "--asset-type",
        args.asset_type,
        "--currency",
        args.currency,
        "--date-from",
        args.date_from,
        "--date-to",
        args.date_to,
        "--horizon-days",
        str(args.horizon_days),
        "--baseline-method",
        args.baseline_method,
        "--ma-window",
        str(args.ma_window),
        "--seed",
        str(args.seed),
        "--out",
        str(report_path),
    ]
    subprocess.check_call(cmd)

    print(f"[OK] run_dir={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
