"""合格した単勝の型の参考表示(限定運用 limited-v1・specs/207-limited-display)。読み取りだけ。

`scripts/roi_loop/limited/run.py` が書く artifacts/roi_loop/limited/ の
state.json と <日>/decisions.jsonl を読む。
- 表示してよいのは、整合の停止がなく、当日なら
  heartbeat が 10 分以内のときだけ。それ以外は 200 の ``unavailable``(理由つき)で、
  判断は 1 件も返さない。
- 返す判断は、発走前に公開したもの(published_before_post)だけ。
  お金は動かさない(購入の導線は持たない)。
- 仮想記録(record)は監視用。採否・継続・停止には使わない(過去データだけで決める)。
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from horseracing_eval.independent_heads import repository_root
from pydantic import BaseModel, ValidationError

ROOT_DIR = repository_root() / "artifacts" / "roi_loop" / "limited"
JST = dt.timezone(dt.timedelta(hours=9))
STALE_AFTER = dt.timedelta(minutes=10)
VERSION = "limited-v1"

NOTES = [
    "過去データだけの検証(2003〜2009 年・1 回だけの採点)で、"
    "回収率 113.7%・偶然を除いた下限 104.1% だった型です。",
    "ただしその上乗せのうち約 9 ポイントは、当時の締切前のオッズの動きによるものでした。",
    "同じ規則を 2013〜2026 年に当てると、馬体重なしで 104.0%、馬体重ありで 106.5%"
    "(どちらも偶然を否定できない)。",
    "今後の利益を保証するものではありません。"
    "お金を動かす提案ではなく、単勝 100 円の仮想記録として表示しています。",
]

router = APIRouter()

Reason = Literal[
    "not_generated", "invalid_file", "stale", "integrity_failed",
    "input_incomplete", "no_model_for_year", "job_error",
]


def _stop_reason(integrity: list[str]) -> tuple[Reason, list[str]]:
    """run.py が state.json に書く停止の理由を、画面の文言の種類に分ける。

    重いものから順に決める(固定との不一致 > ジョブのエラー > 年の束なし > 入力の欠け)。
    知らない理由は integrity_failed(安全側)。detail は画面に出してよい理由だけ(年・欠けの件数)。
    """
    if any(x.startswith(("SHA:", "LOCK_")) for x in integrity):
        return "integrity_failed", []
    if any(x.startswith("ERROR") or x == "RECORD_UNAVAILABLE" for x in integrity):
        return "job_error", []
    years = [x for x in integrity if x.startswith("NO_MODEL_FOR_YEAR:")]
    if years:
        return "no_model_for_year", years
    inputs = [x for x in integrity if x.startswith("INPUT_")]
    if inputs and len(inputs) == len(integrity):
        return "input_incomplete", inputs
    return "integrity_failed", []


class LimitedCandidate(BaseModel):
    horse_number: int
    odds: float
    p: float
    ev: float


class LimitedDecision(BaseModel):
    race_id: str
    post_at: dt.datetime
    decided_at: dt.datetime
    tyb_acquired_at: dt.datetime
    field: int
    candidates: list[LimitedCandidate]


class LimitedRecord(BaseModel):
    since: dt.date
    bets: int
    hits: int
    stake: float
    pnl: float
    pending: int
    roi: float | None


class LimitedDecisionsResponse(BaseModel):
    status: Literal["available", "unavailable"]
    reason: Reason | None = None
    detail: list[str] = []
    version: str = VERSION
    date: dt.date
    heartbeat: dt.datetime | None = None
    notes: list[str] = NOTES
    decisions: list[LimitedDecision] = []
    record: LimitedRecord | None = None


class _State(BaseModel):
    version: Literal["limited-v1"]
    heartbeat: dt.datetime
    integrity: list[str]
    display: bool
    record: LimitedRecord


def _decisions(path: Path, day: dt.date, now: dt.datetime) -> list[LimitedDecision]:
    """判断の行と公開の印(PUBLISHED)を突き合わせ、発走前に公開したものだけを返す。

    版・日付・時刻の関係が規則に合わない行が 1 つでもあれば ValueError(ファイルごと信用しない)。
    """
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    pub = {r["race_id"]: r for r in rows if r.get("status") == "PUBLISHED"}
    out: list[LimitedDecision] = []
    for r in rows:
        if r.get("version") != VERSION or r.get("date") != day.isoformat():
            raise ValueError("version_or_date")
        if r.get("status") != "OK":
            continue
        p = pub.get(r["race_id"])
        if p is None or not p.get("published_before_post"):
            continue
        post = dt.datetime.fromisoformat(r["post_at"])
        decided = dt.datetime.fromisoformat(r["decided_at"])
        published = dt.datetime.fromisoformat(p["published_at"])
        acquired = dt.datetime.fromisoformat(r["tyb_acquired_at"])
        in_order = acquired <= decided <= published < post
        if not (in_order and published <= now + dt.timedelta(minutes=1)):
            raise ValueError("time_order")
        cset = set(r["candidates"])
        cands = [
            LimitedCandidate(horse_number=n, odds=o, p=q, ev=e)
            for n, o, q, e in zip(r["horses"], r["odds"], r["p"], r["ev"], strict=True)
            if n in cset
        ]
        # 掲載規則(期待値 > 1.0)に合わない行は信用しない
        if any(c.ev <= 1.0 for c in cands) or len(cands) != len(cset):
            raise ValueError("candidate_rule_violated")
        out.append(
            LimitedDecision(
                race_id=r["race_id"],
                post_at=post,
                decided_at=decided,
                tyb_acquired_at=acquired,
                field=len(r["horses"]),
                candidates=cands,
            )
        )
    return sorted(out, key=lambda d: d.post_at)


def read_limited(
    day: dt.date, root: Path | None = None, now: dt.datetime | None = None
) -> LimitedDecisionsResponse:
    root = root or ROOT_DIR
    now = now or dt.datetime.now(JST)
    try:
        raw = (root / "state.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return LimitedDecisionsResponse(status="unavailable", reason="not_generated", date=day)
    try:
        st = _State.model_validate(json.loads(raw))
    except (ValueError, ValidationError):
        return LimitedDecisionsResponse(status="unavailable", reason="invalid_file", date=day)
    base = {"date": day, "heartbeat": st.heartbeat, "record": st.record}
    if st.integrity:
        reason, detail = _stop_reason(st.integrity)
        return LimitedDecisionsResponse(status="unavailable", reason=reason, detail=detail, **base)
    if not st.display:
        return LimitedDecisionsResponse(status="unavailable", reason="integrity_failed", **base)
    if st.heartbeat.tzinfo is None or st.heartbeat > now + dt.timedelta(minutes=1):
        return LimitedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    # 当日は、判断の計算が止まっていたら出さない(ジョブは 1 分ごとに一日中動く)
    if day >= now.astimezone(JST).date() and now - st.heartbeat > STALE_AFTER:
        return LimitedDecisionsResponse(status="unavailable", reason="stale", **base)
    try:
        decisions = _decisions(root / day.isoformat() / "decisions.jsonl", day, now)
    except (ValueError, KeyError, TypeError, ValidationError):
        return LimitedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    return LimitedDecisionsResponse(status="available", decisions=decisions, **base)


@router.get("/limited/decisions", response_model=LimitedDecisionsResponse)
def limited_decisions(
    date: Annotated[dt.date | None, Query()] = None,
) -> LimitedDecisionsResponse:
    return read_limited(date or dt.datetime.now(JST).date())
