"""いつ開いても、そのときある最新の補正 × 最新の単勝オッズで出す期待値(specs/227 v2)。読み取りだけ。

利用者の要望(2026-12-19): 「前日」「x 分前」は、その時点では必ず予想できていたいという意味で、
x 分前ちょうどに作るという意味ではない。そこで期待値を時点に縛らず、
読み出しのときに手元にある、いちばん情報の多い補正と、いちばん新しいオッズを組み合わせる。

補正 f は、すでに動いている 3 つの判断の記録から読むだけ(新しく作らない・lock のファイルは変えない):

- ``tyb``: 直前(limited-v1・JRDB の直前情報と馬体重)。記録の ev は e^f に比例する。
- ``t30``: 発走 30 分前(limited-t30-v1・JRA 公式の馬体重)。同上。
- ``t60``: 発走 60 分前(limited-t60-v1・馬体重が出た時点)。
  30 分前の版と同じ作り方で、スロットだけが早い。
- ``prev``: 前日 23:30(timed-v1・馬体重なし)。記録の p は softmax(a·log q + b·f) なので、
  年の係数 a・b(models/<年>/coef.json)から f を戻す。期待値は直前の表と同じ式
  softmax(log q + f) × オッズ で出す(a・b の較正をかけたほうは、帯と回収率が合わなかった)。

期待値 = e^f ÷ Σ(e^f ÷ オッズ)。和は今の出走馬だけでとる(取消・除外の馬は外して計算し直す)。
オッズは、発走前に観測した DB の単勝オッズがそろっていればそれを使い、無ければ判断のときのオッズ
(前日は JRDB の基準オッズ=予想オッズ)を使う。

帯の表は、補正の段ごとの過去の表(根拠の折りたたみ用)。お金は動かさない(購入の導線は持たない)。
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends
from horseracing_eval.independent_heads import repository_root
from pydantic import BaseModel
from sqlalchemy.orm import Session

from . import limited, live_roi, queries
from .deps import get_session

VERSION = "live-ev-v1"
TIMED_ROOT = repository_root() / "artifacts" / "roi_loop" / "timed-v1" / "live"
TIMED_MODELS = repository_root() / "artifacts" / "roi_loop" / "timed-v1" / "models"
PREV_TABLE = live_roi.Table.model_validate(
    json.loads(Path(__file__).with_name("live_ev_prev_v1.json").read_text(encoding="utf-8"))
)

#: 226(発走 30 分前の版)の読み取りが limited にあれば使う。無い版では 30 分前の段を飛ばす
T30_VERSION: str | None = getattr(limited, "T30_VERSION", None)
T30_ROOT_DIR: Path | None = getattr(limited, "T30_ROOT_DIR", None)

#: 発走 60 分前の版(馬体重が出た時点・scripts/roi_loop/limited/t60.py)
T60_VERSION = "limited-t60-v1"
T60_ROOT_DIR = repository_root() / "artifacts" / "roi_loop" / "limited-t60"

Stage = Literal["tyb", "t30", "t60", "prev"]
STAGES: tuple[Stage, ...] = ("tyb", "t30", "t60", "prev")  # 情報の多い順
OddsSource = Literal["current", "decision", "kijun"]
SkipReason = Literal[
    "not_decided", "unavailable", "field_changed", "invalid_file", "no_model_for_year"
]

NOTES = [
    "期待値は、市場の確率(単勝オッズから作る)を JRDB の情報で補正した勝率 × 単勝オッズです。",
    "補正は、そのときある中でいちばん情報の多いもの(前日 → 発走 30 分前 → 直前)を使い、"
    "オッズは発走前に届いたいちばん新しいものを使います。オッズが動けば値も動きます。",
    "どの補正とどの時点のオッズの組合せでも、過去データ(2003〜2026 年)で期待値の高さと"
    "単勝の回収率はそろっていました。"
    "1 レースごとの結果は大きく振れ、利益を保証するものではありません。",
]


class LiveEvHorse(BaseModel):
    horse_number: int
    odds: float
    p: float
    ev: float
    #: オッズ 30 倍以上(帯の平均からの振れが大きい)
    volatile: bool


class Skipped(BaseModel):
    stage: Stage
    reason: SkipReason


class LiveEvResponse(BaseModel):
    status: Literal["available", "unavailable"]
    reason: Literal["not_decided", "field_changed", "invalid_race"] | None = None
    version: str = VERSION
    race_id: str
    #: 使った補正の段と、その補正を作った時刻
    stage: Stage | None = None
    stage_decided_at: dt.datetime | None = None
    #: current = DB の今の単勝オッズ・decision = その判断のときのオッズ
    #: kijun = JRDB の基準オッズ(前日)
    odds_source: OddsSource | None = None
    odds_at: dt.datetime | None = None
    post_at: dt.datetime | None = None
    #: 今の出走馬の値(馬番順)
    horses: list[LiveEvHorse] = []
    #: 補正を作ったときにはいて、今は出走しない馬(取消・除外)。外して計算し直した
    excluded: list[int] = []
    #: 使わなかった、より新しい段と、その理由
    skipped: list[Skipped] = []
    notes: list[str] = NOTES
    #: 使った段の、期待値の帯ごとの過去の単勝の回収率(根拠の折りたたみ用)
    bands: list[live_roi.Band] = []


class _Stage(BaseModel):
    stage: Stage
    decided_at: dt.datetime
    post_at: dt.datetime
    odds_at: dt.datetime
    #: {馬番: e^f に比例する重み}
    weight: dict[int, float]
    #: {馬番: 判断のときのオッズ}(前日は基準オッズ)
    odds: dict[int, float]


def _finite_pos(xs) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in xs)


def _limited_stage(
    stage: Stage, day: dt.date, race_id: str, now: dt.datetime, roots: dict[str, Path]
) -> _Stage | SkipReason:
    # _read は (一覧の応答, 表示できる判断の元の行, …) を返す。後ろに足された要素は使わない
    if stage == "tyb":
        got = limited._read(day, roots[stage], now)
    elif T30_VERSION is None or roots.get("t30") is None:
        return "unavailable"
    else:
        got = limited._read(day, roots[stage], now, T30_VERSION)
    res, rows = got[0], got[1]
    if res.status == "unavailable":
        return "unavailable"
    row = rows.get(race_id)
    if row is None:
        return "not_decided"
    d = next(x for x in res.decisions if x.race_id == race_id)
    numbers, odds, ev = row["horses"], row["odds"], row["ev"]
    if len(set(numbers)) != len(numbers) or not live_roi.consistent(odds, row["p"], ev):
        return "invalid_file"
    return _Stage(
        stage=stage,
        decided_at=d.decided_at,
        post_at=d.post_at,
        odds_at=d.tyb_acquired_at,
        weight=dict(zip(numbers, ev, strict=True)),
        odds=dict(zip(numbers, odds, strict=True)),
    )


def _t60_stage(day: dt.date, race_id: str, now: dt.datetime, root: Path) -> _Stage | SkipReason:
    """発走 60 分前の版(limited-t60-v1・scripts/roi_loop/limited/t60.py)。形は 30 分前の版と同じ。

    limited の読み取りは版を 2 つしか受け付けないので、同じ止める条件をここで持つ
    (整合の停止・表示なし・当日の監視の停止・版と日付の違い・時刻の順・発走前の公開)。
    """
    try:
        st = json.loads((root / "state.json").read_text(encoding="utf-8"))
        hb = dt.datetime.fromisoformat(st["heartbeat"])
    except FileNotFoundError:
        return "unavailable"
    except (ValueError, KeyError, TypeError):
        return "invalid_file"
    if st.get("version") != T60_VERSION or st.get("integrity") or not st.get("display"):
        return "unavailable"
    if hb.tzinfo is None or hb > now + dt.timedelta(minutes=1):
        return "invalid_file"
    if day >= now.astimezone(limited.JST).date() and now - hb > limited.STALE_AFTER:
        return "unavailable"
    try:
        lines = (
            (root / day.isoformat() / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
        )
        rows = [json.loads(x) for x in lines if x.strip()]
    except FileNotFoundError:
        return "not_decided"
    except ValueError:
        return "invalid_file"
    if any(r.get("version") != T60_VERSION or r.get("date") != day.isoformat() for r in rows):
        return "invalid_file"
    row = next((r for r in rows if r.get("race_id") == race_id and r.get("status") == "OK"), None)
    pub = next(
        (r for r in rows if r.get("race_id") == race_id and r.get("status") == "PUBLISHED"), None
    )
    if row is None or pub is None or not pub.get("published_before_post"):
        return "not_decided"
    try:
        numbers, odds, ev = row["horses"], row["odds"], row["ev"]
        acquired = dt.datetime.fromisoformat(row["odds_observed_at"])
        decided = dt.datetime.fromisoformat(row["decided_at"])
        published = dt.datetime.fromisoformat(pub["published_at"])
        post = dt.datetime.fromisoformat(row["post_at"])
        ok = (
            len(set(numbers)) == len(numbers)
            and live_roi.consistent(odds, row["p"], ev)
            and acquired <= decided <= published < post
            and published <= now + dt.timedelta(minutes=1)
        )
    except (KeyError, TypeError, ValueError):
        return "invalid_file"
    if not ok:
        return "invalid_file"
    return _Stage(
        stage="t60",
        decided_at=decided,
        post_at=post,
        odds_at=acquired,
        weight=dict(zip(numbers, ev, strict=True)),
        odds=dict(zip(numbers, odds, strict=True)),
    )


def _prev_stage(
    day: dt.date, race_id: str, now: dt.datetime, root: Path, models: Path
) -> _Stage | SkipReason:
    """timed-v1 の前日の判断(公開したもの)から、e^f に比例する重みを戻す。"""
    try:
        st = json.loads((root / "state.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "unavailable"
    except ValueError:
        return "invalid_file"
    if st.get("version") != "timed-v1" or st.get("integrity") or not st.get("display"):
        return "unavailable"
    d = root / day.isoformat()
    try:
        rows = [
            json.loads(x)
            for x in (d / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        pubs = [
            json.loads(x)
            for x in (d / "published.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
    except FileNotFoundError:
        return "not_decided"
    except ValueError:
        return "invalid_file"
    row = next((r for r in rows if r.get("race_id") == race_id and r.get("status") == "OK"), None)
    pub = next(
        (p for p in pubs if p.get("race_id") == race_id and p.get("status") == "PUBLISHED"), None
    )
    if row is None or pub is None or not pub.get("published_before_post"):
        return "not_decided"
    try:
        coef = json.loads((models / str(day.year) / "coef.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "no_model_for_year"
    try:
        if (
            row.get("version") != "timed-v1"
            or row.get("date") != day.isoformat()
            or coef.get("year") != day.year
        ):
            return "invalid_file"
        a, b = float(coef["a"]), float(coef["b"])
        numbers, big_o, p = row["horses"], row["O"], row["p"]
        decided = dt.datetime.fromisoformat(row["decided_at"])
        published = dt.datetime.fromisoformat(pub["published_at"])
        post = dt.datetime.fromisoformat(row["post_at"])
        if post.tzinfo is None:
            post = post.replace(tzinfo=limited.JST)
    except (KeyError, TypeError, ValueError):
        return "invalid_file"
    ok = (
        len(numbers) == len(big_o) == len(p)
        and len(set(numbers)) == len(numbers)
        and _finite_pos(big_o)
        and all(o >= 1 for o in big_o)
        and _finite_pos(p)
        and abs(math.fsum(p) - 1) <= 1e-6
        and b > 0
        and math.isfinite(a)
        and decided <= published < post
        and published <= now + dt.timedelta(minutes=1)
    )
    if not ok:
        return "invalid_file"
    inv_sum = math.fsum(1 / o for o in big_o)
    # p ∝ q^a · e^{b f}(q = (1/O) ÷ Σ(1/O))→ f = (log p − a·log q) ÷ b(定数の差はレースの中で消える)
    f = [(math.log(x) - a * math.log((1 / o) / inv_sum)) / b for x, o in zip(p, big_o, strict=True)]
    top = max(f)
    return _Stage(
        stage="prev",
        decided_at=decided,
        post_at=post,
        odds_at=decided,
        weight={n: math.exp(x - top) for n, x in zip(numbers, f, strict=True)},
        odds=dict(zip(numbers, big_o, strict=True)),
    )


def read_live_ev(
    race_id: str,
    day: dt.date,
    current: limited.CurrentOdds,
    now: dt.datetime | None = None,
    roots: dict[str, Path] | None = None,
) -> LiveEvResponse:
    now = now or dt.datetime.now(limited.JST)
    roots = roots or {
        "tyb": limited.ROOT_DIR,
        "t30": T30_ROOT_DIR,
        "t60": T60_ROOT_DIR,
        "prev": TIMED_ROOT,
        "models": TIMED_MODELS,
    }
    runners = set(current.odds)
    skipped: list[Skipped] = []
    field_changed = False
    for stage in STAGES:
        s = (
            _prev_stage(day, race_id, now, roots["prev"], roots["models"])
            if stage == "prev"
            else _t60_stage(day, race_id, now, roots["t60"])
            if stage == "t60"
            else _limited_stage(stage, day, race_id, now, roots)
        )
        if not isinstance(s, _Stage):
            skipped.append(Skipped(stage=stage, reason=s))
            continue
        # 今の出走馬が分からないとき(DB に出走馬が無い)は、判断のときの出走馬で出す
        field = runners or set(s.weight)
        if not field <= set(s.weight) or len(field) < 2:
            skipped.append(Skipped(stage=stage, reason="field_changed"))
            field_changed = True
            continue
        numbers = sorted(field)
        at = current.observed_at
        use_current = (
            bool(runners)
            and at is not None
            and at < s.post_at
            and at <= now + dt.timedelta(minutes=1)
            and at >= s.odds_at
            and all((o := current.odds.get(n)) is not None and 1.0 <= o < math.inf for n in numbers)
        )
        if use_current:
            odds = [float(current.odds[n]) for n in numbers]  # type: ignore[arg-type]
            source: OddsSource = "current"
            odds_at = at
        else:
            odds = [s.odds[n] for n in numbers]
            source = "kijun" if stage == "prev" else "decision"
            odds_at = s.odds_at
        w = [s.weight[n] for n in numbers]
        total = math.fsum(x / o for x, o in zip(w, odds, strict=True))
        ev = [x / total for x in w]
        horses = [
            LiveEvHorse(horse_number=n, odds=o, p=e / o, ev=e, volatile=o >= live_roi.VOLATILE_ODDS)
            for n, o, e in zip(numbers, odds, ev, strict=True)
        ]
        return LiveEvResponse(
            status="available",
            race_id=race_id,
            stage=stage,
            stage_decided_at=s.decided_at,
            odds_source=source,
            odds_at=odds_at,
            post_at=s.post_at,
            horses=horses,
            excluded=sorted(set(s.weight) - field),
            skipped=skipped,
            bands=(PREV_TABLE if stage == "prev" else live_roi.TABLE).bands,
        )
    return LiveEvResponse(
        status="unavailable",
        reason="field_changed" if field_changed else "not_decided",
        race_id=race_id,
        skipped=skipped,
    )


@limited.router.get("/limited/races/{race_id}/live", response_model=LiveEvResponse)
def live_ev(race_id: str, session: Annotated[Session, Depends(get_session)]):
    """227 v2: いつ開いても、そのときある最新の補正 × 最新の単勝オッズで出す全頭の期待値。"""
    if not re.fullmatch(r"[0-9]{12}", race_id):
        return limited._err(422, "invalid_race_id", "race_id must be 12 digits")
    race = queries.get_race(session, race_id)
    if race is None or race.race_date is None:
        return limited._err(404, "race_not_found", f"race {race_id} not found")
    current = limited.CurrentOdds(
        observed_at=race.win_odds_observed_at,
        odds={
            int(number or 0): None if odds is None else float(odds)
            for number, _hid, odds, _updated in queries.win_odds(session, race_id)
        },
    )
    return read_live_ev(race_id, race.race_date, current)
