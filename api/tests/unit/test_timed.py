"""timed-v1(前日の参考の買い・specs/211)の読み取り API。"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest

from horseracing_api import timed as TM

JST = TM.JST
DAY = dt.date(2026, 12, 19)
NOW = dt.datetime(2026, 12, 19, 9, 0, tzinfo=JST)
CUT = dt.datetime(2026, 12, 18, 23, 30, tzinfo=JST)


def _state(root: Path, *, integrity=(), heartbeat=NOW - dt.timedelta(minutes=2), display=None):
    st = {"version": "timed-v1", "time_point": "prev", "heartbeat": heartbeat.isoformat(), "integrity": list(integrity),
          "display": not integrity if display is None else display,
          "record": {"since": "2026-12-19", "bets": 0, "hits": 0, "stake": 0.0, "pnl": 0.0, "pending": 0, "refunds": 0, "roi": None}}
    (root / "state.json").write_text(json.dumps(st))


def _race(rid: str, p: list[float], O: list[float], pick, post="2026-12-19T10:00+09:00", r=None):
    n = len(p)
    p, O, r = list(p), list(O), list(r or [1.0] * n)
    return {"race_id": rid, "date": DAY.isoformat(), "version": "timed-v1", "time_point": "prev", "decision_id": rid[-4:] + "x",
            "decided_at": (CUT + dt.timedelta(minutes=1)).isoformat(), "status": "OK", "post_at": post,
            "horses": list(range(1, n + 1)), "O": O, "p": p, "r": r, "ev": [a * b * c for a, b, c in zip(p, O, r)], "pick": pick}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _day(root: Path, rows: list[dict], *, published=CUT + dt.timedelta(minutes=2), status="PUBLISHED", extra=None, pub_rows=None):
    d = root / DAY.isoformat()
    d.mkdir(parents=True, exist_ok=True)
    (d / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pubs = pub_rows if pub_rows is not None else rows
    (d / "published.jsonl").write_text("".join(json.dumps(
        {"race_id": r["race_id"], "date": DAY.isoformat(), "version": "timed-v1", "time_point": "prev",
         "decision_id": r["decision_id"], "status": "PUBLISHED", "published_at": published.isoformat(),
         "valid_until": "2026-12-19T16:25+09:00", "published_before_post": True}) + "\n" for r in pubs))
    meta = {"date": DAY.isoformat(), "version": "timed-v1", "status": status, "cutoff": CUT.isoformat(),
            "decided_at": (CUT + dt.timedelta(minutes=1)).isoformat(), "published_at": published.isoformat(),
            "valid_until": "2026-12-19T16:25+09:00", "decisions_sha256": _sha(d / "decisions.jsonl"),
            "published_sha256": _sha(d / "published.jsonl"), **(extra or {})}
    (d / "day.json").write_text(json.dumps(meta))
    return d


P = [0.15, 0.15, 0.056, 0.08, 0.0075]
O = [3.0, 8.0, 25.0, 12.0, 40.0]  # 期待値 0.45・1.2・1.4・0.96・0.3。3 番は期待値最大だが 20 倍超 → 2 番


@pytest.fixture
def hist():
    return TM.TimedHistory(period="p", bets=1, hits=0, roi=0.9, lower=0.8, loss_per_100=10.0, controls_roi={}, by_year=[],
                           replay_races=1, replay_changed=0)


def test_available_and_pick(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "available" and r.day.status == "PUBLISHED" and not r.day.after_post
    assert r.races[0].pick.horse_number == 2 and r.races[0].field == 5


def test_no_pick_when_nothing_over_threshold(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", [0.15, 0.1, 0.008, 0.008, 0.0075], O, None)])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).races[0].pick is None


@pytest.mark.parametrize("pick", [3, 1, None])
def test_pick_rule_violation_is_invalid(tmp_path, hist, pick):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, pick)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == "invalid_file" and r.races == []


def test_tie_takes_lower_number(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", [0.3, 0.3, 0.01, 0.01, 0.01], [4.0, 4.0, 25.0, 12.0, 40.0], 1)])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).races[0].pick.horse_number == 1


def test_unpublished_rows_hidden(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2), _race("202606050102", P, O, 2)],
         pub_rows=[_race("202606050101", P, O, 2)])
    assert [x.race_id for x in TM.read_timed(DAY, tmp_path, NOW, history=hist).races] == ["202606050101"]


def test_tampered_published_invalid(tmp_path, hist):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2)])
    with (d / "published.jsonl").open("a") as f:
        f.write("\n")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


@pytest.mark.parametrize("bad", ["ev", "p_one", "r_low", "o_zero", "dup_horse", "nan"])
def test_bad_numbers_invalid(tmp_path, hist, bad):
    _state(tmp_path)
    r = _race("202606050101", P, O, 2)
    if bad == "ev":
        r["ev"][0] += 1e-12
    elif bad == "p_one":
        r["p"][4], r["ev"][4] = 1.0, 40.0
    elif bad == "r_low":
        r["r"][4], r["ev"][4] = 0.1, 0.0075 * 40.0 * 0.1
    elif bad == "o_zero":
        r["O"][4], r["ev"][4] = 0.0, 0.0
    elif bad == "dup_horse":
        r["horses"][4] = 4
    elif bad == "nan":
        r["ev"][4] = float("nan")
    _day(tmp_path, [r])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_day_json_not_a_dict_invalid(tmp_path, hist):
    _state(tmp_path)
    d = tmp_path / DAY.isoformat()
    d.mkdir()
    (d / "day.json").write_text("[1, 2]")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_settlement_shown(tmp_path, hist):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2)])
    (d / "settle.jsonl").write_text(json.dumps({"decision_id": "0101x", "refund": False, "return": 800.0}) + "\n")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).races[0].settlement.returned == 800.0


def test_tampered_decisions_invalid(tmp_path, hist):
    _state(tmp_path)
    d = _day(tmp_path, [_race("202606050101", P, O, 2)])
    with (d / "decisions.jsonl").open("a") as f:
        f.write("\n")
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_published_after_post_invalid(tmp_path, hist):
    _state(tmp_path)
    _day(tmp_path, [_race("202606050101", P, O, 2, post="2026-12-18T23:31+09:00")])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_decided_before_cutoff_invalid(tmp_path, hist):
    _state(tmp_path)
    r = _race("202606050101", P, O, 2)
    r["decided_at"] = (CUT - dt.timedelta(minutes=5)).isoformat()
    _day(tmp_path, [r])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "invalid_file"


def test_stale_today_but_not_past_days(tmp_path, hist):
    _state(tmp_path, heartbeat=NOW - dt.timedelta(minutes=16))
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "stale"
    later = dt.datetime(2026, 12, 21, 9, 0, tzinfo=JST)
    _state(tmp_path, heartbeat=later - dt.timedelta(hours=3))
    r = TM.read_timed(DAY, tmp_path, later, history=hist)
    assert r.status == "available" and r.day.after_post


@pytest.mark.parametrize(("integrity", "reason"), [
    (["SHA:scripts/x.py"], "integrity_failed"), (["ERROR:ValueError"], "job_error"),
    (["NO_MODEL_FOR_YEAR:2027"], "no_model_for_year"), (["SOMETHING_NEW"], "integrity_failed"),
])
def test_stop_reasons(tmp_path, hist, integrity, reason):
    _state(tmp_path, integrity=integrity)
    _day(tmp_path, [_race("202606050101", P, O, 2)])
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "unavailable" and r.reason == reason and r.races == [] and r.history is not None


def test_not_generated_and_not_decided(tmp_path, hist):
    assert TM.read_timed(DAY, tmp_path, NOW, history=hist).reason == "not_generated"
    _state(tmp_path)
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.status == "available" and r.day.status == "NOT_DECIDED"


def test_day_unavailable_reasons(tmp_path, hist):
    _state(tmp_path)
    d = tmp_path / DAY.isoformat()
    d.mkdir()
    (d / "day.json").write_text(json.dumps({"date": DAY.isoformat(), "version": "timed-v1", "status": "UNAVAILABLE",
                                            "cutoff": CUT.isoformat(), "reasons": ["INPUT_MISSING:KYI"]}))
    r = TM.read_timed(DAY, tmp_path, NOW, history=hist)
    assert r.day.status == "UNAVAILABLE" and r.day.reasons == ["INPUT_MISSING:KYI"] and r.races == []


def test_history_checks_sha(tmp_path):
    bad = tmp_path / "r.json"
    bad.write_text("{}")
    assert TM.read_history(bad, bad) is None
    h = TM.read_history()
    assert h is not None and h.bets == 74410 and round(h.roi, 4) == 0.9658 and h.replay_changed == 18


def test_default_date():
    assert TM.default_date(dt.datetime(2026, 12, 18, 18, 59, tzinfo=JST)) == dt.date(2026, 12, 18)
    assert TM.default_date(dt.datetime(2026, 12, 18, 19, 0, tzinfo=JST)) == dt.date(2026, 12, 19)
