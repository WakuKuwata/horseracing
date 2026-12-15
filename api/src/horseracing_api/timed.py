"""前日の参考の買い(timed-v1・specs/211-timed-reference-display)。読み取りだけ。

`scripts/roi_loop/timed_v1/run.py` が書く artifacts/roi_loop/timed-v1/live/ の
state.json・<日>/day.json・<日>/decisions.jsonl・<日>/published.jsonl・<日>/settle.jsonl を読む。
- 判断は前日 23:30 の締切で一度だけ公開したもの(published.jsonl に PUBLISHED の印があるもの)だけを返す。
- 整合の停止がある、または当日・翌日なのに監視(5 分ごと)が 15 分止まっているときは、
  200 の ``unavailable``(理由つき)で判断を 1 件も返さない。
- 過去の成績表(第 6 回の研究の値)と判断時点の再生の結果は、sha を照合して常に返す。
- お金は動かさない(購入の導線は持たない)。仮想記録(record)は監視用で、採否・継続・停止には使わない。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from horseracing_eval.independent_heads import repository_root
from pydantic import BaseModel, ValidationError

REPO = repository_root()
ROOT_DIR = REPO / "artifacts" / "roi_loop" / "timed-v1" / "live"
RESULT = REPO / "docs" / "roi-loop-20261211" / "past-cycle-r6.json"
RESULT_SHA256 = "e59c1db1e003b8b36de7e78b517af8584c969960d48e2320f319646c458aa236"
REPLAY = REPO / "docs" / "roi-loop-20261211" / "timed-v1-replay-2026.json"
REPLAY_SHA256 = "9def837a25e6dc4c3af1c64049d0652091f384894b36cafd8a1aa671581e32df"
JST = dt.timezone(dt.timedelta(hours=9))
STALE_AFTER = dt.timedelta(minutes=15)
EVE_FROM = dt.time(19, 0)
VERSION = "timed-v1"
THR, CAP = 0.9, 20.0  # 2026 年の規則(manifest の rule と同じ。行がこれに合わなければ信用しない)

NOTES = [
    "過去データだけの検証(第 6 回・2003〜2026-11-08・1 回だけの採点)で、決めておいた 3 つの対照"
    "(同じ年・同じオッズ上限の全馬/同じレースを人気順に同じ頭数/補正なしの市場だけのモデル)"
    "より回収率が高かった買い方です。比べたのは回収率で、損の額ではありません。",
    "損は出ます。過去の回収率は 96.6% で、100% を下回ります。利益は保証しません。",
    "年別の回収率は 90.6〜107.3%。直近 5 年(2022〜26)は 90.6・91.4・96.4・97.3・96.9% です。",
    "過去の成績は、確定時の出走馬と保存庫の最終版の KYI で計算した研究の値です。"
    "前日の出走予定馬(最終版の KYI)で計算し直すと、2026 年(1/1〜11/8)は 2,585 レース中 18 レース(0.7%)で"
    "選ぶ馬が変わります(最終版の KYI による代理の再生)。",
    "O は JRDB の KYI の基準オッズ(予想オッズ)で、市場の価格ではありません。"
    "r̂ は、締切までの値動き(確定オッズ ÷ O)を過去から見込んだ補正です。",
    "期待値 = p × O × r̂。p は市場(O から作る確率)と補正 f を合わせた勝つ確率です。"
    "期待値が 0.9 を超え、O が 20 倍以下の馬のうち、期待値が最大の 1 頭を選びます。",
    "払戻は公式払戻。お金を動かす提案ではなく、単勝 100 円の仮想記録として表示しています。",
]

router = APIRouter()

Reason = Literal["not_generated", "invalid_file", "stale", "integrity_failed", "no_model_for_year", "job_error"]


def _stop_reason(integrity: list[str]) -> tuple[Reason, list[str]]:
    if any(x.startswith(("SHA:", "LOCK_")) for x in integrity):
        return "integrity_failed", []
    if any(x.startswith("ERROR") or x == "RECORD_UNAVAILABLE" for x in integrity):
        return "job_error", []
    years = [x for x in integrity if x.startswith("NO_MODEL_FOR_YEAR:")]
    if years and len(years) == len(integrity):
        return "no_model_for_year", years
    return "integrity_failed", []


class TimedPick(BaseModel):
    horse_number: int
    O: float
    p: float
    r: float
    ev: float


class TimedSettlement(BaseModel):
    refund: bool
    returned: float


class TimedRace(BaseModel):
    race_id: str
    status: Literal["OK", "UNAVAILABLE"]
    reasons: list[str] = []
    post_at: dt.datetime | None = None
    field: int | None = None
    pick: TimedPick | None = None
    settlement: TimedSettlement | None = None


class TimedDay(BaseModel):
    status: Literal["PUBLISHED", "UNAVAILABLE", "NOT_DECIDED"]
    cutoff: dt.datetime | None = None
    decided_at: dt.datetime | None = None
    published_at: dt.datetime | None = None
    valid_until: dt.datetime | None = None
    after_post: bool = False
    reasons: list[str] = []


class TimedRecord(BaseModel):
    since: dt.date
    bets: int
    hits: int
    stake: float
    pnl: float
    pending: int
    refunds: int
    roi: float | None


class TimedYear(BaseModel):
    year: int
    bets: int
    hits: int
    roi: float


class TimedHistory(BaseModel):
    period: str
    bets: int
    hits: int
    roi: float
    lower: float
    loss_per_100: float
    controls_roi: dict[str, float]
    by_year: list[TimedYear]
    replay_races: int
    replay_changed: int


class TimedDecisionsResponse(BaseModel):
    status: Literal["available", "unavailable"]
    reason: Reason | None = None
    detail: list[str] = []
    version: str = VERSION
    time_point: Literal["prev"] = "prev"
    date: dt.date
    heartbeat: dt.datetime | None = None
    notes: list[str] = NOTES
    history: TimedHistory | None = None
    day: TimedDay | None = None
    races: list[TimedRace] = []
    record: TimedRecord | None = None


class _State(BaseModel):
    version: Literal["timed-v1"]
    time_point: Literal["prev"]
    heartbeat: dt.datetime
    integrity: list[str]
    display: bool
    record: TimedRecord


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_history(result: Path = RESULT, replay: Path = REPLAY) -> TimedHistory | None:
    """第 6 回の前日の成績(研究の値)。sha が固定と違えば出さない(None)。"""
    try:
        if _sha(result) != RESULT_SHA256 or _sha(replay) != REPLAY_SHA256:
            return None
        tp = json.loads(result.read_text(encoding="utf-8"))["time_points"]["prev"]
        rp = json.loads(replay.read_text(encoding="utf-8"))
        g = tp["gate"]
        years = [
            TimedYear(year=int(y), bets=v["bets"], hits=v["hits"], roi=v["roi"])
            for y, v in sorted(tp["diagnostics"]["by_year"].items())
        ]
        return TimedHistory(
            period="2003-01-01〜2026-11-08", bets=g["bets"], hits=g["hits"], roi=g["roi"], lower=g["lower"],
            loss_per_100=(1 - g["roi"]) * 100, controls_roi=tp["controls_roi"], by_year=years,
            replay_races=rp["N"], replay_changed=rp["changed"],
        )
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        return None


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _num(v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError("number")
    return float(v)


def _check_horses(r: dict) -> None:
    """数値の範囲と期待値の式(p × O × r̂ をそのまま掛けた値)を確かめる。"""
    horses, O, pp, rr, ev = r["horses"], r["O"], r["p"], r["r"], r["ev"]
    if not (len(horses) == len(O) == len(pp) == len(rr) == len(ev) >= 5):
        raise ValueError("lengths")
    if len(set(horses)) != len(horses) or not all(isinstance(h, int) and not isinstance(h, bool) and h >= 1 for h in horses):
        raise ValueError("horses")
    for o, p, q, e in zip(O, pp, rr, ev, strict=True):
        o, p, q, e = _num(o), _num(p), _num(q), _num(e)
        if not (o > 0 and 0 < p < 1 and 0.2 <= q <= 5 and e == p * o * q):
            raise ValueError("values")


def _races(root: Path, day: dt.date, meta: dict, now: dt.datetime) -> list[TimedRace]:
    """判断の行(decisions.jsonl)と公開の印(published.jsonl)を突き合わせる。
    規則・版・日付・時刻・数値に合わない行が 1 つでもあれば ValueError。"""
    path, ppath = root / "decisions.jsonl", root / "published.jsonl"
    if meta.get("decisions_sha256") != _sha(path) or meta.get("published_sha256") != _sha(ppath):
        raise ValueError("decisions_sha")
    rows = _rows(path)
    pubs = _rows(ppath)
    pub = {r["decision_id"]: r for r in pubs}
    if len(pub) != len(pubs) or len({r["decision_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate_decision")
    settled = {r["decision_id"]: r for r in _rows(root / "settle.jsonl")}
    cutoff = dt.datetime.fromisoformat(meta["cutoff"])
    out: list[TimedRace] = []
    for r in rows:
        if r.get("version") != VERSION or r.get("date") != day.isoformat() or r.get("time_point") != "prev":
            raise ValueError("version_or_date")
        p = pub.get(r["decision_id"])
        if p is None or p.get("status") != "PUBLISHED":
            continue  # 印の無い判断は出さない
        decided = dt.datetime.fromisoformat(r["decided_at"])
        published = dt.datetime.fromisoformat(p["published_at"])
        if not (cutoff <= decided <= published <= now + dt.timedelta(minutes=1)):
            raise ValueError("time_order")
        if r["status"] == "UNAVAILABLE":
            out.append(TimedRace(race_id=r["race_id"], status="UNAVAILABLE", reasons=r.get("reasons", [])))
            continue
        if r["status"] != "OK":
            raise ValueError("status")
        post = dt.datetime.fromisoformat(r["post_at"])
        if not (published < post and p.get("published_before_post") is True):
            raise ValueError("published_after_post")
        _check_horses(r)
        horses, O, pp, rr, ev = r["horses"], r["O"], r["p"], r["r"], r["ev"]
        ok = [e > THR and o <= CAP for e, o in zip(ev, O, strict=True)]
        best = max((e for e, k in zip(ev, ok, strict=True) if k), default=None)
        want = next((h for h, e, k in sorted(zip(horses, ev, ok, strict=True)) if k and e == best), None)
        if r.get("pick") != want:
            raise ValueError("pick_rule_violated")
        pick = None
        if want is not None:
            i = horses.index(want)
            pick = TimedPick(horse_number=want, O=O[i], p=pp[i], r=rr[i], ev=ev[i])
        s = settled.get(r["decision_id"])
        out.append(TimedRace(
            race_id=r["race_id"], status="OK", post_at=post, field=len(horses), pick=pick,
            settlement=TimedSettlement(refund=s["refund"], returned=s["return"]) if s else None,
        ))
    return sorted(out, key=lambda x: (x.post_at or dt.datetime.max.replace(tzinfo=JST), x.race_id))


def default_date(now: dt.datetime) -> dt.date:
    """19 時からは翌日の判断(前日の締切は 23:30)を既定にする。"""
    local = now.astimezone(JST)
    return local.date() + dt.timedelta(days=1) if local.time() >= EVE_FROM else local.date()


def read_timed(day: dt.date, root: Path | None = None, now: dt.datetime | None = None,
               history: TimedHistory | None = None) -> TimedDecisionsResponse:
    root = root or ROOT_DIR
    now = now or dt.datetime.now(JST)
    hist = history if history is not None else read_history()
    try:
        raw = (root / "state.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return TimedDecisionsResponse(status="unavailable", reason="not_generated", date=day, history=hist)
    except OSError:
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", date=day, history=hist)
    try:
        st = _State.model_validate(json.loads(raw))
    except (ValueError, TypeError, ValidationError):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", date=day, history=hist)
    base = {"date": day, "heartbeat": st.heartbeat, "record": st.record, "history": hist}
    if st.integrity:
        reason, detail = _stop_reason(st.integrity)
        return TimedDecisionsResponse(status="unavailable", reason=reason, detail=detail, **base)
    if not st.display:
        return TimedDecisionsResponse(status="unavailable", reason="integrity_failed", **base)
    if st.heartbeat.tzinfo is None or st.heartbeat > now + dt.timedelta(minutes=1):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    if day >= now.astimezone(JST).date() and now - st.heartbeat > STALE_AFTER:
        return TimedDecisionsResponse(status="unavailable", reason="stale", **base)
    droot = root / day.isoformat()
    try:
        meta = json.loads((droot / "day.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return TimedDecisionsResponse(status="available", day=TimedDay(status="NOT_DECIDED"), **base)
    except (OSError, ValueError):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    try:
        if not isinstance(meta, dict) or meta.get("version") != VERSION or meta.get("date") != day.isoformat():
            raise ValueError("day_meta")
        valid = dt.datetime.fromisoformat(meta["valid_until"]) if meta.get("valid_until") else None
        d = TimedDay(
            status=meta["status"], cutoff=meta.get("cutoff"), decided_at=meta.get("decided_at"),
            published_at=meta.get("published_at"), valid_until=valid,
            after_post=bool(valid is not None and now > valid), reasons=meta.get("reasons", []),
        )
        races = _races(droot, day, meta, now) if d.status == "PUBLISHED" else []
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ValidationError):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    return TimedDecisionsResponse(status="available", day=d, races=races, **base)


@router.get("/timed/decisions", response_model=TimedDecisionsResponse)
def timed_decisions(date: Annotated[dt.date | None, Query()] = None) -> TimedDecisionsResponse:
    now = dt.datetime.now(JST)
    return read_timed(date or default_date(now), now=now)
