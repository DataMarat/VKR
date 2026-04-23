from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReportEnvelope:
    schema_version: str
    run_id: str
    created_at: str
    kind: str  # baseline | nn | walk_forward
    ticker: str
    date_from: str
    date_to: str
    horizon_days: int
    payload: dict[str, Any]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_report_json(path: Path, report: ReportEnvelope) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(asdict(report), f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
