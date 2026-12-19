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
import re
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from horseracing_eval import stable_slots
from horseracing_eval.independent_heads import repository_root
from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from . import live_roi, live_roi_place, queries
from .deps import get_session

ROOT_DIR = repository_root() / "artifacts" / "roi_loop" / "limited"
#: 226: 発走 30 分前の版(scripts/roi_loop/limited/t30.py が書く)。
#: 式と帯の表は limited-v1 と同じで、入力の時点だけが違う
T30_ROOT_DIR = repository_root() / "artifacts" / "roi_loop" / "limited-t30"
T30_EVENTS_ROOT = repository_root() / "artifacts" / "jrdb-morning184" / "runs"
T30_VERSION = "limited-t30-v1"
JST = dt.timezone(dt.timedelta(hours=9))
STALE_AFTER = dt.timedelta(minutes=10)
VERSION = "limited-v1"
TYB_UNSUITABLE = frozenset({
    "NO_VERSION_IN_WINDOW", "RACE_NOT_IN_VERSION", "ROSTER_MISMATCH", "POST_TIME_UNKNOWN",
    "ACQUIRED_OUTSIDE_WINDOW", "ACQUIRED_TOO_LATE", "FIELD_NOT_COMPLETE",
    "ODDS_TAKEN_OUTSIDE_WINDOW", "ODDS_TAKEN_AFTER_ACQUISITION",
})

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
    #: 同じ期待値の帯の、過去の単勝の回収率(222・live_roi_v1.json)
    past_roi: float
    past_roi_since_2019: float
    #: オッズ 30 倍以上(帯の平均からの振れが大きい)
    volatile: bool


class LimitedDecision(BaseModel):
    race_id: str
    post_at: dt.datetime
    decided_at: dt.datetime
    tyb_acquired_at: dt.datetime
    field: int
    candidates: list[LimitedCandidate]
    #: 222: 候補ではないが、過去の回収率が 90% 以上の帯(期待値 0.9 以上)に入る馬
    near: list[LimitedCandidate]
    #: 222 §11: 複勝の期待値 1.2 以上の馬(判断時の値)。使えないときは空と理由
    place: list[live_roi_place.PlaceHorse] = []
    place_reason: live_roi_place.PlaceReason | None = None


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
    version: Literal["limited-v1", "limited-t30-v1"]
    heartbeat: dt.datetime
    integrity: list[str]
    display: bool
    record: LimitedRecord


def _candidate(horse_number: int, odds: float, p: float, ev: float) -> LimitedCandidate:
    band = live_roi.band_for(ev)
    return LimitedCandidate(
        horse_number=horse_number, odds=odds, p=p, ev=ev,
        past_roi=band.roi, past_roi_since_2019=band.roi_since_2019,
        volatile=odds >= live_roi.VOLATILE_ODDS,
    )


def _decisions(
    path: Path, day: dt.date, now: dt.datetime, version: str = VERSION
) -> tuple[list[tuple[LimitedDecision, dict]], set[str]]:
    """判断の行と公開の印(PUBLISHED)を突き合わせ、発走前に公開したものだけを返す。

    画面用の形と全頭の値が入った元の行の組、および判断を出せなかったレースを返す。
    版・日付・時刻の関係が規則に合わない行が 1 つでもあれば ValueError(ファイルごと信用しない)。
    """
    if not path.exists():
        return [], set()
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    pub = {r["race_id"]: r for r in rows if r.get("status") == "PUBLISHED"}
    out: list[tuple[LimitedDecision, dict]] = []
    unavailable = set()
    for r in rows:
        if r.get("version") != version or r.get("date") != day.isoformat():
            raise ValueError("version_or_date")
        status = r.get("status")
        if status != "OK":
            failed = (
                isinstance(status, str)
                and (status.startswith("T30_") if version == T30_VERSION else status in TYB_UNSUITABLE)
            )
            if failed or status == "FIELD_UNDER_5":
                unavailable.add(r["race_id"])
            continue
        p = pub.get(r["race_id"])
        if p is None or not p.get("published_before_post"):
            if p is not None:
                unavailable.add(r["race_id"])
            continue
        post = dt.datetime.fromisoformat(r["post_at"])
        decided = dt.datetime.fromisoformat(r["decided_at"])
        published = dt.datetime.fromisoformat(p["published_at"])
        # 判断に使ったオッズの時刻(limited-v1 は TYB の受領・226 は JRA 公式オッズの観測)
        acquired = dt.datetime.fromisoformat(
            r["tyb_acquired_at"] if version == VERSION else r["odds_observed_at"]
        )
        in_order = acquired <= decided <= published < post
        if not (in_order and published <= now + dt.timedelta(minutes=1)):
            raise ValueError("time_order")
        cset = set(r["candidates"])
        field = [
            _candidate(n, o, q, e)
            for n, o, q, e in zip(r["horses"], r["odds"], r["p"], r["ev"], strict=True)
        ]
        cands = [c for c in field if c.horse_number in cset]
        # 掲載規則(期待値 > 1.0)に合わない行は信用しない
        if any(c.ev <= 1.0 for c in cands) or len(cands) != len(cset):
            raise ValueError("candidate_rule_violated")
        # 複勝の帯の表は TYB の複勝オッズで測ったもので、226 では出さない
        place, place_reason = (
            live_roi_place.place_reference(r) if version == VERSION else ([], None)
        )
        out.append(
            (
                LimitedDecision(
                    race_id=r["race_id"],
                    post_at=post,
                    decided_at=decided,
                    tyb_acquired_at=acquired,
                    field=len(field),
                    candidates=cands,
                    near=[
                        c for c in field
                        if c.horse_number not in cset and live_roi.band_for(c.ev).reference
                    ],
                    place=place,
                    place_reason=place_reason,
                ),
                r,
            )
        )
    return sorted(out, key=lambda x: x[0].post_at), unavailable


def read_limited(
    day: dt.date, root: Path | None = None, now: dt.datetime | None = None
) -> LimitedDecisionsResponse:
    return _read(day, root or ROOT_DIR, now or dt.datetime.now(JST))[0]


def _read(
    day: dt.date, root: Path, now: dt.datetime, version: str = VERSION
) -> tuple[LimitedDecisionsResponse, dict[str, dict], set[str]]:
    """一覧の応答と表示できる判断の元の行、判断を出せなかったレース。"""

    def stop(**kw) -> tuple[LimitedDecisionsResponse, dict[str, dict], set[str]]:
        return LimitedDecisionsResponse(status="unavailable", **({"version": version} | kw)), {}, set()

    try:
        raw = (root / "state.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return stop(reason="not_generated", date=day)
    try:
        st = _State.model_validate(json.loads(raw))
    except (ValueError, ValidationError):
        return stop(reason="invalid_file", date=day)
    base = {"date": day, "heartbeat": st.heartbeat, "record": st.record, "version": version}
    if st.version != version:
        return stop(reason="invalid_file", **base)
    if st.integrity:
        reason, detail = _stop_reason(st.integrity)
        return stop(reason=reason, detail=detail, **base)
    if not st.display:
        return stop(reason="integrity_failed", **base)
    if st.heartbeat.tzinfo is None or st.heartbeat > now + dt.timedelta(minutes=1):
        return stop(reason="invalid_file", **base)
    # 当日は、判断の計算が止まっていたら出さない(ジョブは 1 分ごとに一日中動く)
    if day >= now.astimezone(JST).date() and now - st.heartbeat > STALE_AFTER:
        return stop(reason="stale", **base)
    try:
        decisions, unavailable = _decisions(root / day.isoformat() / "decisions.jsonl", day, now, version)
    except (ValueError, KeyError, TypeError, ValidationError):
        return stop(reason="invalid_file", **base)
    return (
        LimitedDecisionsResponse(
            status="available", decisions=[d for d, _ in decisions], **base
        ),
        {d.race_id: row for d, row in decisions},
        unavailable,
    )


class CurrentOdds(BaseModel):
    """DB にある今の単勝オッズ(races.win_odds_observed_at がその観測時刻)。"""

    observed_at: dt.datetime | None
    #: 出走する馬の {馬番: オッズ}。欠けは None
    odds: dict[int, float | None]


class LimitedHorse(LimitedCandidate):
    #: 過去の回収率が 90% 以上の帯か
    reference: bool


CurrentReason = Literal["after_post", "field_changed", "odds_missing", "no_newer_odds"]
DecisionUnavailable = Literal["not_decided", "auto_fetch_failed", "awaiting_decision", "acquisition_failed"]


class LimitedRaceResponse(BaseModel):
    status: Literal["available", "unavailable"]
    reason: Reason | DecisionUnavailable | None = None
    detail: list[str] = []
    version: str = VERSION
    race_id: str
    heartbeat: dt.datetime | None = None
    notes: list[str] = live_roi.NOTES
    bands: list[live_roi.Band] = live_roi.TABLE.bands
    post_at: dt.datetime | None = None
    decided_at: dt.datetime | None = None
    #: 判断に使ったオッズが届いた時刻
    odds_at: dt.datetime | None = None
    #: 発走30分前の自動取得に失敗し、手動更新のJRA公式データを採用した場合
    decision_source: Literal["manual_refresh"] | None = None
    #: 判断に使ったオッズでの値(記録のまま・全頭)
    horses: list[LimitedHorse] = []
    #: 今のオッズで計算し直した値(読み取り時に計算・保存しない)。使えないときは空と理由
    current_at: dt.datetime | None = None
    current: list[LimitedHorse] = []
    current_reason: CurrentReason | None = None
    #: 222 §11: 複勝の期待値 1.2 以上の馬(判断時の値だけ・今のオッズでは計算し直さない)
    place: list[live_roi_place.PlaceHorse] = []
    place_reason: live_roi_place.PlaceReason | None = None
    place_notes: list[str] = live_roi_place.NOTES
    place_bands: list[live_roi.Band] = live_roi_place.TABLE.bands


def _horse(horse_number: int, odds: float, p: float, ev: float) -> LimitedHorse:
    return LimitedHorse(
        **_candidate(horse_number, odds, p, ev).model_dump(),
        reference=live_roi.band_for(ev).reference,
    )


def _current_reason(
    current: CurrentOdds, decided: LimitedDecision, horses: set[int], now: dt.datetime
) -> CurrentReason | None:
    """今のオッズを使えない理由(使えるなら None)。"""
    at = current.observed_at
    if now >= decided.post_at or (at is not None and at >= decided.post_at):
        return "after_post"
    if set(current.odds) != horses:
        return "field_changed"
    if at is None or not (decided.tyb_acquired_at < at <= now + dt.timedelta(minutes=1)):
        return "no_newer_odds"
    if any(o is None or not 1.0 <= o < float("inf") for o in current.odds.values()):
        return "odds_missing"
    return None


def _t30_auto_fetch_failed(race_id: str, post_at: dt.datetime, now: dt.datetime) -> bool:
    """対象回の封印済み結果から、JRA公式のオッズを取得できなかったことを確認する。"""
    day = post_at.astimezone(JST).date()
    pattern = re.compile(rf"prediction-{re.escape(race_id)}-[0-9a-f]{{10}}-30")
    events = T30_EVENTS_ROOT / day.isoformat() / "events"
    for event in events.glob(f"prediction-{race_id}-*-30"):
        if pattern.fullmatch(event.name) is None:
            continue
        try:
            row = stable_slots.read_sealed(event / "result.json", "event_sha")
            capture = row["official_win_place_snapshot"]["status"]
            if (
                row.get("event_key") == event.name and row.get("kind") == "prediction"
                and row.get("race_id") == race_id and row.get("offset_minutes") == 30
                and stable_slots.instant(row["reference_post"]) == post_at
                and post_at - dt.timedelta(minutes=30)
                <= stable_slots.instant(row["started_at"])
                <= stable_slots.instant(row["completed_at"]) <= now
                and (capture == "ODDS_CAPTURE_UNAVAILABLE" or (
                    capture == "OFFICIAL_QUOTE_NOT_COLLECTED" and row.get("status") == "NOT_READY"
                    and row.get("reasons")
                ))
            ):
                return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return False


def read_limited_race(
    race_id: str,
    day: dt.date,
    current: CurrentOdds,
    root: Path | None = None,
    now: dt.datetime | None = None,
    version: str = VERSION,
    *,
    post_at: dt.datetime | None = None,
) -> LimitedRaceResponse:
    """1 レースの全頭の期待値と、その帯の過去の回収率(specs/222)。止める条件は一覧と同じ。

    version=T30_VERSION なら発走 30 分前の版(specs/226)。
    読む置き場と、判断に使ったオッズの時刻の欄だけが違う。
    """
    now = now or dt.datetime.now(JST)
    res, rows, unavailable = _read(day, root or (ROOT_DIR if version == VERSION else T30_ROOT_DIR), now, version)
    base = {"race_id": race_id, "heartbeat": res.heartbeat, "version": version}
    if res.status == "unavailable":
        return LimitedRaceResponse(
            status="unavailable", reason=res.reason, detail=res.detail, **base
        )
    row = rows.get(race_id)
    if row is None:
        unavailable_reason: DecisionUnavailable = "not_decided"
        if race_id in unavailable:
            unavailable_reason = "acquisition_failed"
        elif post_at is not None and post_at.utcoffset() is not None and day == now.astimezone(JST).date():
            if version == T30_VERSION:
                if now >= post_at:
                    unavailable_reason = "acquisition_failed"
                elif now >= post_at - dt.timedelta(minutes=15):
                    unavailable_reason = "awaiting_decision"
                elif _t30_auto_fetch_failed(race_id, post_at, now):
                    unavailable_reason = "auto_fetch_failed"
            elif now >= post_at - dt.timedelta(minutes=3):
                unavailable_reason = "acquisition_failed"
        return LimitedRaceResponse(
            status="unavailable", reason=unavailable_reason, post_at=post_at, **base,
        )
    decided = next(d for d in res.decisions if d.race_id == race_id)
    numbers, odds, ev = row["horses"], row["odds"], row["ev"]
    if len(set(numbers)) != len(numbers) or not live_roi.consistent(odds, row["p"], ev):
        return LimitedRaceResponse(status="unavailable", reason="invalid_file", **base)
    reason = _current_reason(current, decided, set(numbers), now)
    recomputed: list[LimitedHorse] = []
    if reason is None:
        now_odds = [float(current.odds[n]) for n in numbers]
        now_ev = live_roi.ev_at_odds(ev, now_odds)
        recomputed = [
            _horse(n, o, e / o, e) for n, o, e in zip(numbers, now_odds, now_ev, strict=True)
        ]
    odds_source = row.get("odds_source")
    return LimitedRaceResponse(
        status="available",
        post_at=decided.post_at,
        decided_at=decided.decided_at,
        odds_at=decided.tyb_acquired_at,
        decision_source="manual_refresh" if (
            version == T30_VERSION and isinstance(odds_source, dict)
            and odds_source.get("kind") == "manual_refresh"
        ) else None,
        horses=[_horse(*x) for x in zip(numbers, odds, row["p"], ev, strict=True)],
        current_at=current.observed_at if reason is None else None,
        current=recomputed,
        current_reason=reason,
        place=decided.place,
        place_reason=decided.place_reason,
        **base,
    )


@router.get("/limited/decisions", response_model=LimitedDecisionsResponse)
def limited_decisions(
    date: Annotated[dt.date | None, Query()] = None,
) -> LimitedDecisionsResponse:
    return read_limited(date or dt.datetime.now(JST).date())


@router.get("/limited/races/{race_id}", response_model=LimitedRaceResponse)
def limited_race(race_id: str, session: Annotated[Session, Depends(get_session)]):
    return _race(race_id, session, VERSION)


@router.get("/limited/races/{race_id}/t30", response_model=LimitedRaceResponse)
def limited_race_t30(race_id: str, session: Annotated[Session, Depends(get_session)]):
    """226: 発走 30 分前(JRA 公式の馬体重とオッズ)で決めた期待値。形は limited/races と同じ。"""
    return _race(race_id, session, T30_VERSION)


def _race(race_id: str, session: Session, version: str):
    if not re.fullmatch(r"[0-9]{12}", race_id):
        return _err(422, "invalid_race_id", "race_id must be 12 digits")
    race = queries.get_race(session, race_id)
    if race is None or race.race_date is None:
        return _err(404, "race_not_found", f"race {race_id} not found")
    current = CurrentOdds(
        observed_at=race.win_odds_observed_at,
        # 馬番の無い出走馬がいれば 0 番として残し、出走馬の不一致にする
        odds={
            int(number or 0): None if odds is None else float(odds)
            for number, _hid, odds, _updated in queries.win_odds(session, race_id)
        },
    )
    return read_limited_race(race_id, race.race_date, current, version=version, post_at=race.post_time)


def _err(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"status": status, "code": code, "detail": detail}
    )


# 227 v2: いつ開いても最新の補正 × 最新のオッズで出す期待値。
# この router に経路を足す(app.py は変えない)
from . import live_ev as _live_ev  # noqa: E402,F401
