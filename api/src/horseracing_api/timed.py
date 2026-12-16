"""前日の参考の買い(timed-v1・specs/211-timed-reference-display)。読み取りだけ。

`scripts/roi_loop/timed_v1/run.py` が書く artifacts/roi_loop/timed-v1/live/ の
state.json・<日>/day.json・<日>/decisions.jsonl・<日>/published.jsonl・<日>/settle.jsonl と、
年の登録(scripts/roi_loop/timed_v1/lock.json の years・年 → manifest の sha と規則)を読む。
- 判断は前日 23:30 の締切で一度だけ公開したもの(published.jsonl に PUBLISHED の印があるもの)だけを返す。
- 整合の停止がある、当日・翌日なのに監視(5 分ごと)が 15 分止まっている、監視が照合した lock の世代が今の lock と違う、
  要求の日の年が lock に登録されていない、のどれかなら 200 の ``unavailable``(理由つき)で判断を 1 件も返さない。
- 規則は lock に登録された、その年の manifest の rule(第 6 回の 36 候補のどれか・null は買わない年)。
  判断の行と日のメタの年・manifest の sha・規則が登録と一致しなければ、ファイルごと信用しない。
  年・規則の欄の無い行(2026 年の最初の版)は、日のメタの manifest の sha が登録と一致するときだけ、登録の規則で読む。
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
LOCK = REPO / "scripts" / "roi_loop" / "timed_v1" / "lock.json"
RESULT = REPO / "docs" / "roi-loop-20261211" / "past-cycle-r6.json"
RESULT_SHA256 = "e59c1db1e003b8b36de7e78b517af8584c969960d48e2320f319646c458aa236"
REPLAY = REPO / "docs" / "roi-loop-20261211" / "timed-v1-replay-2026.json"
REPLAY_SHA256 = "9def837a25e6dc4c3af1c64049d0652091f384894b36cafd8a1aa671581e32df"
JST = dt.timezone(dt.timedelta(hours=9))
STALE_AFTER = dt.timedelta(minutes=15)
EVE_FROM = dt.time(19, 0)
VERSION = "timed-v1"
FIRST_YEAR = 2026
# 第 6 回の規則の候補(scripts/roi_loop/timed/r6.py の CANDS と同じ 36 通り・同じ並び)
RULES = [{"thr": t, "cap": c, "payout_adjust": a, "per_race": u}
         for t in (0.9, 1.0, 1.1) for c in (None, 20, 10) for a in (False, True) for u in ("top1", "all")]

BASE_NOTES = [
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
]
PAYOUT_NOTE = "払戻は公式払戻。お金を動かす提案ではなく、単勝 100 円の仮想記録として表示しています。"


def _rule_text(rule: dict) -> str:
    head = "期待値 = p × O × r̂。" if rule["payout_adjust"] else "期待値 = p × O(r̂ の補正は使いません)。"
    cond = f"期待値が {rule['thr']:.1f} を超え" + (f"、O が {rule['cap']} 倍以下の" if rule["cap"] is not None else "る")
    tail = "馬のうち、期待値が最大の 1 頭を選びます。" if rule["per_race"] == "top1" else "馬をすべて選びます(1 レースに複数頭のことがあります)。"
    return head + "p は市場(O から作る確率)と補正 f を合わせた勝つ確率です。" + cond + tail


def notes_for(year: int, registered: bool, rule: dict | None) -> list[str]:
    """注記。規則の部分は登録された規則から作る(2026 年は最初の版の文と同じ)。"""
    if not registered:
        mid = [f"{year} 年の規則はまだ登録されていません。"]
    elif rule is None:
        mid = [f"{year} 年は、{year - 1} 年までの成績で規則を選ぶ条件(点数 300・的中 30・下限 90%)を満たす買い方が無かったため、"
               "買いを出しません。"]
    else:
        mid = ([] if year == FIRST_YEAR else [f"{year} 年の規則は、{year - 1} 年までの成績だけで選び直したものです。"]) + [_rule_text(rule)]
    return BASE_NOTES + mid + [PAYOUT_NOTE]


NOTES = notes_for(FIRST_YEAR, True, RULES[6])  # 2026 年(期待値 > 0.9・O ≤ 20・補正あり・1 頭)

router = APIRouter()

Reason = Literal["not_generated", "invalid_file", "stale", "integrity_failed", "no_model_for_year", "job_error", "lock_changed"]


def _stop_reason(integrity: list[str]) -> tuple[Reason, list[str]]:
    if any(x.startswith(("SHA:", "LOCK_")) for x in integrity):
        return "integrity_failed", []
    if any(x.startswith("ERROR") or x == "RECORD_UNAVAILABLE" for x in integrity):
        return "job_error", []
    years = [x for x in integrity if x.startswith("NO_MODEL_FOR_YEAR:")]
    if years and len(years) == len(integrity):
        return "no_model_for_year", years
    return "integrity_failed", []


class TimedRule(BaseModel):
    thr: float
    cap: int | None
    payout_adjust: bool
    per_race: Literal["top1", "all"]


class TimedSettlement(BaseModel):
    refund: bool
    returned: float


class TimedPick(BaseModel):
    horse_number: int
    O: float
    p: float
    r: float
    ev: float
    settlement: TimedSettlement | None = None


class TimedRace(BaseModel):
    race_id: str
    status: Literal["OK", "UNAVAILABLE"]
    reasons: list[str] = []
    post_at: dt.datetime | None = None
    field: int | None = None
    pick: TimedPick | None = None  # 1 頭の規則のときだけ(picks の先頭と同じ)
    settlement: TimedSettlement | None = None  # 同上
    picks: list[TimedPick] = []


class TimedDay(BaseModel):
    status: Literal["PUBLISHED", "UNAVAILABLE", "NOT_DECIDED", "NO_BET_YEAR"]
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
    predict_year: int | None = None
    rule: TimedRule | None = None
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
    lock_sha256: str | None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon(rule: object) -> str:
    """型まで含めて比べる(20 と 20.0・True と 1 を区別する)。"""
    return json.dumps(rule, sort_keys=True)


_RULE_SET = {_canon(r) for r in RULES}


def rule_ok(rule: object) -> bool:
    return rule is None or _canon(rule) in _RULE_SET


def read_lock(path: Path = LOCK) -> tuple[dict[int, dict] | None, str | None]:
    """年の登録(lock.json の years)と lock のバイト列の sha。形が違えば (None, sha)。"""
    try:
        raw = path.read_bytes()
    except OSError:
        return None, None
    lsha = hashlib.sha256(raw).hexdigest()
    try:
        ys = json.loads(raw)["years"]
        out = {}
        for k, v in ys.items():
            y = int(k)
            m = v["manifest_sha256"]
            if str(y) != k or y < FIRST_YEAR or not isinstance(m, str) or len(m) != 64 or "rule" not in v or not rule_ok(v["rule"]):
                return None, lsha
            out[y] = {"manifest_sha256": m, "rule": v["rule"]}
        return (out or None), lsha
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, lsha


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


def _check_horses(r: dict, rule: dict) -> None:
    """数値の範囲と期待値の式(補正ありは p × O × r̂、なしは p × O をそのまま掛けた値)を確かめる。"""
    horses, O, pp, rr, ev = r["horses"], r["O"], r["p"], r["r"], r["ev"]
    if not (len(horses) == len(O) == len(pp) == len(rr) == len(ev) >= 5):
        raise ValueError("lengths")
    if len(set(horses)) != len(horses) or not all(isinstance(h, int) and not isinstance(h, bool) and h >= 1 for h in horses):
        raise ValueError("horses")
    for o, p, q, e in zip(O, pp, rr, ev, strict=True):
        o, p, q, e = _num(o), _num(p), _num(q), _num(e)
        want = p * o * q if rule["payout_adjust"] else p * o
        if not (o > 0 and 0 < p < 1 and 0.2 <= q <= 5 and e == want):
            raise ValueError("values")


def select(horses: list[int], O: list[float], ev: list[float], rule: dict) -> list[int]:
    """規則で選ぶ馬番(r6.bet_mask と同じ: 期待値 > 閾値・O ≤ 上限・1 頭なら最大で同点は馬番の若い方)。"""
    ok = [(h, e) for h, o, e in sorted(zip(horses, O, ev, strict=True))
          if e > rule["thr"] and (rule["cap"] is None or o <= rule["cap"])]
    if rule["per_race"] == "all":
        return [h for h, _ in ok]
    if not ok:
        return []
    best = max(e for _, e in ok)
    return [next(h for h, e in ok if e == best)]


_ROW_KEYS = ("predict_year", "rule", "manifest_sha256")


def _is_int(v: object) -> bool:
    return type(v) is int


def _row_matches(r: dict, day: dt.date, ent: dict) -> bool:
    """行の年・規則・manifest の sha が登録と一致すること。3 つとも無い行(最初の版)は 2026 年だけ認め、
    日のメタの照合に任せる。最初の版の行なら True。"""
    have = [k in r for k in _ROW_KEYS]
    if not any(have):
        if day.year != FIRST_YEAR:
            raise ValueError("row_keys_missing")
        return True
    if not all(have):
        raise ValueError("row_keys")
    if not _is_int(r["predict_year"]) or r["predict_year"] != day.year or r["manifest_sha256"] != ent["manifest_sha256"] \
            or _canon(r["rule"]) != _canon(ent["rule"]):
        raise ValueError("row_registration")
    return False


def decision_id(day: dt.date, race_id: str, bundle_sha: str, manifest_sha: str) -> str:
    """run.py と同じ式(版・時点・日・レース・束の sha・manifest の sha)。"""
    return hashlib.sha256(f"{VERSION}|prev|{day}|{race_id}|{bundle_sha}|{manifest_sha}".encode()).hexdigest()[:16]


def _settled(rows: list[dict]) -> dict[tuple[str, int], dict]:
    """精算の行(判断 ID × 馬番)。重複・型の違い・負や非有限の払戻があれば ValueError。"""
    out: dict[tuple[str, int], dict] = {}
    for s in rows:
        k = (s.get("decision_id"), s.get("horse"))
        ret = s.get("return")
        if not (isinstance(k[0], str) and _is_int(k[1]) and k[1] >= 1) or k in out:
            raise ValueError("settle_key")
        if type(s.get("refund")) is not bool or isinstance(ret, bool) or not isinstance(ret, (int, float)) \
                or not math.isfinite(ret) or ret < 0 or (s["refund"] and ret != 0):
            raise ValueError("settle_value")
        out[k] = s
    return out


def _races(root: Path, day: dt.date, meta: dict, now: dt.datetime, ent: dict) -> list[TimedRace]:
    """判断の行(decisions.jsonl)と公開の印(published.jsonl)を突き合わせる。
    規則・版・日付・時刻・数値・登録に合わない行が 1 つでもあれば ValueError。"""
    rule = ent["rule"]
    path, ppath = root / "decisions.jsonl", root / "published.jsonl"
    if meta.get("decisions_sha256") != _sha(path) or meta.get("published_sha256") != _sha(ppath):
        raise ValueError("decisions_sha")
    rows = _rows(path)
    pubs = _rows(ppath)
    pub = {r["decision_id"]: r for r in pubs}
    if len(pub) != len(pubs) or len({r["decision_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate_decision")
    settled = _settled(_rows(root / "settle.jsonl"))
    cutoff = dt.datetime.fromisoformat(meta["cutoff"])
    out: list[TimedRace] = []
    if len({r.get("race_id") for r in rows}) != len(rows):
        raise ValueError("duplicate_race")
    for r in rows:
        if r.get("version") != VERSION or r.get("date") != day.isoformat() or r.get("time_point") != "prev":
            raise ValueError("version_or_date")
        legacy = _row_matches(r, day, ent)
        if r["decision_id"] != decision_id(day, r["race_id"], r["bundle_sha256"], ent["manifest_sha256"]):
            raise ValueError("decision_id")
        p = pub.get(r["decision_id"])
        if p is None or p.get("status") != "PUBLISHED":
            continue  # 印の無い判断は出さない
        if (p.get("race_id"), p.get("date"), p.get("version"), p.get("time_point")) != (r["race_id"], r["date"], VERSION, "prev"):
            raise ValueError("published_row_mismatch")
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
        _check_horses(r, rule)
        horses, O, pp, rr, ev = r["horses"], r["O"], r["p"], r["r"], r["ev"]
        want = select(horses, O, ev, rule)
        top1 = rule["per_race"] == "top1"
        if not legacy:  # パッチ後の行: picks は必須(馬番は厳密な整数)
            if "picks" not in r or not isinstance(r["picks"], list) or not all(_is_int(h) for h in r["picks"]):
                raise ValueError("picks_type")
            pk = r.get("pick")
            if r["picks"] != want or (pk is not None and not _is_int(pk)) or pk != ((want[0] if want else None) if top1 else None):
                raise ValueError("pick_rule_violated")
        elif "picks" in r or not top1 or (r.get("pick") is not None and not _is_int(r["pick"])) \
                or r.get("pick") != (want[0] if want else None):
            raise ValueError("pick_rule_violated")
        picks = []
        for h in want:
            i = horses.index(h)
            s = settled.get((r["decision_id"], h))
            picks.append(TimedPick(horse_number=h, O=O[i], p=pp[i], r=rr[i], ev=ev[i],
                                   settlement=TimedSettlement(refund=s["refund"], returned=s["return"]) if s else None))
        first = picks[0] if (top1 and picks) else None
        out.append(TimedRace(
            race_id=r["race_id"], status="OK", post_at=post, field=len(horses), pick=first,
            settlement=first.settlement if first else None, picks=picks,
        ))
    return sorted(out, key=lambda x: (x.post_at or dt.datetime.max.replace(tzinfo=JST), x.race_id))


def _meta_matches(meta: dict, day: dt.date, ent: dict) -> None:
    """日のメタの年・規則・manifest の sha が登録と一致すること(状態ごとに必要なものを確かめる)。"""
    status = meta["status"]
    if day.year != FIRST_YEAR and status in ("PUBLISHED", "NO_BET_YEAR") and not ("predict_year" in meta and "rule" in meta):
        raise ValueError("meta_keys_missing")  # 年・規則の欄の無い日のメタは 2026 年の最初の版だけ
    if "predict_year" in meta and (not _is_int(meta["predict_year"]) or meta["predict_year"] != day.year):
        raise ValueError("meta_year")
    if "rule" in meta and _canon(meta["rule"]) != _canon(ent["rule"]):
        raise ValueError("meta_rule")
    if status in ("PUBLISHED", "NO_BET_YEAR") or "manifest_sha256" in meta:
        if meta.get("manifest_sha256") != ent["manifest_sha256"]:
            raise ValueError("meta_manifest")
    if status == "PUBLISHED" and ent["rule"] is None:
        raise ValueError("published_without_rule")
    if status == "NO_BET_YEAR" and (ent["rule"] is not None or meta.get("rule", "missing") is not None):
        raise ValueError("no_bet_with_rule")


def default_date(now: dt.datetime) -> dt.date:
    """19 時からは翌日の判断(前日の締切は 23:30)を既定にする。"""
    local = now.astimezone(JST)
    return local.date() + dt.timedelta(days=1) if local.time() >= EVE_FROM else local.date()


def read_timed(day: dt.date, root: Path | None = None, now: dt.datetime | None = None,
               history: TimedHistory | None = None, lock: Path | None = None) -> TimedDecisionsResponse:
    root = root or ROOT_DIR
    now = now or dt.datetime.now(JST)
    hist = history if history is not None else read_history()
    years, lsha = read_lock(lock or LOCK)
    ent = (years or {}).get(day.year)
    info = {"date": day, "history": hist, "notes": notes_for(day.year, ent is not None, ent["rule"] if ent else None),
            "predict_year": day.year if ent else None,
            "rule": TimedRule(**ent["rule"]) if ent and ent["rule"] is not None else None}
    try:
        raw = (root / "state.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return TimedDecisionsResponse(status="unavailable", reason="not_generated", **info)
    except OSError:
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **info)
    try:
        st = _State.model_validate(json.loads(raw))
    except (ValueError, TypeError, ValidationError):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **info)
    base = {**info, "heartbeat": st.heartbeat, "record": st.record}
    if st.integrity:
        reason, detail = _stop_reason(st.integrity)
        return TimedDecisionsResponse(status="unavailable", reason=reason, detail=detail, **base)
    if not st.display:
        return TimedDecisionsResponse(status="unavailable", reason="integrity_failed", **base)
    if st.heartbeat.tzinfo is None or st.heartbeat > now + dt.timedelta(minutes=1):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    if day >= now.astimezone(JST).date() and now - st.heartbeat > STALE_AFTER:
        return TimedDecisionsResponse(status="unavailable", reason="stale", **base)
    if years is None:
        return TimedDecisionsResponse(status="unavailable", reason="integrity_failed", **base)
    if st.lock_sha256 != lsha:  # 監視が照合した lock と今の lock の世代が違う(登録の最中・古い正常の持ち越し)
        return TimedDecisionsResponse(status="unavailable", reason="lock_changed", **base)
    if ent is None:
        return TimedDecisionsResponse(status="unavailable", reason="no_model_for_year", detail=[f"NO_MODEL_FOR_YEAR:{day.year}"],
                                      **base)
    droot = root / day.isoformat()
    try:
        meta = json.loads((droot / "day.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        if ent["rule"] is None:  # 買わない年: 監視は判断しないので、登録から出す(入力の到着に左右されない)
            return TimedDecisionsResponse(status="available", day=TimedDay(status="NO_BET_YEAR", reasons=[f"NO_BET_YEAR:{day.year}"]),
                                          **base)
        return TimedDecisionsResponse(status="available", day=TimedDay(status="NOT_DECIDED"), **base)
    except (OSError, ValueError):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    try:
        if not isinstance(meta, dict) or meta.get("version") != VERSION or meta.get("date") != day.isoformat():
            raise ValueError("day_meta")
        _meta_matches(meta, day, ent)
        valid = dt.datetime.fromisoformat(meta["valid_until"]) if meta.get("valid_until") else None
        d = TimedDay(
            status=meta["status"], cutoff=meta.get("cutoff"), decided_at=meta.get("decided_at"),
            published_at=meta.get("published_at"), valid_until=valid,
            after_post=bool(valid is not None and now > valid), reasons=meta.get("reasons", []),
        )
        races = _races(droot, day, meta, now, ent) if d.status == "PUBLISHED" else []
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ValidationError):
        return TimedDecisionsResponse(status="unavailable", reason="invalid_file", **base)
    return TimedDecisionsResponse(status="available", day=d, races=races, **base)


@router.get("/timed/decisions", response_model=TimedDecisionsResponse)
def timed_decisions(date: Annotated[dt.date | None, Query()] = None) -> TimedDecisionsResponse:
    now = dt.datetime.now(JST)
    return read_timed(date or default_date(now), now=now)
