"""回収率ループ(docs/roi-loop-20261211)の検証結果のうち、買える時点で直近 3 年 100% 以上だった型の一覧。

読み取り専用。`scripts/roi_loop/export_display.py` が書く artifacts/roi_loop/display.json を読むだけ。
ファイルが無い・壊れている・版が違う場合は 200 の ``unavailable``(理由つき)。0 件は ``available`` と空配列。
この一覧は採用ではない(採用候補は status=candidate だけで、現在 0)。
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from horseracing_eval.independent_heads import repository_root
from pydantic import BaseModel, ValidationError

SCHEMA_VERSION = "roi-loop-display-v1"
DISPLAY_PATH = repository_root() / "artifacts" / "roi_loop" / "display.json"

router = APIRouter()

Reason = Literal[
    "roi_not_above_100",
    "chance_not_excluded",
    "some_year_not_above_100",
    "too_few_races",
    "too_few_hits",
    "depends_on_top10_hits",
    "fragile_to_odds_noise",
    "dev_period_not_above_100",
]


class RoiLoopPattern(BaseModel):
    id: str
    round: int
    code: str
    description: str
    angle: str
    bet_type: str
    timing: Literal["prev", "t10", "tyb"]
    roi: float
    roi_ci_low: float
    roi_ci_high: float
    races: int
    race_share: float
    bets: int
    hits: int
    hit_races: int
    few_hits: bool
    roi_without_top10: float | None
    yearly_roi: list[float | None]
    chance_by_luck: float
    dev_roi: float | None
    status: Literal["candidate", "not_adopted"]
    reasons: list[Reason]


class RoiLoopPeriod(BaseModel):
    start: dt.date
    end: dt.date


class RoiLoopFile(BaseModel):
    schema_version: Literal["roi-loop-display-v1"]
    generated_at: dt.datetime
    ledger_sha256: str
    period: RoiLoopPeriod
    period_races: int
    tried: int
    adopted: int
    baseline_roi: float
    items: list[RoiLoopPattern]


class RoiLoopPatternsResponse(BaseModel):
    status: Literal["available", "unavailable"]
    reason: Literal["not_generated", "invalid_file"] | None = None
    generated_at: dt.datetime | None = None
    ledger_sha256: str | None = None
    period: RoiLoopPeriod | None = None
    period_races: int | None = None
    tried: int | None = None
    adopted: int | None = None
    baseline_roi: float | None = None
    items: list[RoiLoopPattern] = []


def read_display(path: Path | None = None) -> RoiLoopPatternsResponse:
    path = path or DISPLAY_PATH
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return RoiLoopPatternsResponse(status="unavailable", reason="not_generated")
    try:
        body = RoiLoopFile.model_validate(json.loads(raw))
    except (ValueError, ValidationError):
        return RoiLoopPatternsResponse(status="unavailable", reason="invalid_file")
    if any(item.roi < 1.0 for item in body.items):  # 掲載条件を満たさない行が混じったファイルは信用しない
        return RoiLoopPatternsResponse(status="unavailable", reason="invalid_file")
    return RoiLoopPatternsResponse(status="available", **body.model_dump(exclude={"schema_version"}))


@router.get("/roi-loop/patterns", response_model=RoiLoopPatternsResponse)
def roi_loop_patterns() -> RoiLoopPatternsResponse:
    return read_display()
