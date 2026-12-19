"""227 v2: いつ開いても、最新の補正 × 最新のオッズで出す期待値(limited/races/{id}/live)。"""

import datetime as dt
import json
import math

import pytest

from horseracing_api import limited
from horseracing_api.limited import JST, VERSION, CurrentOdds
from horseracing_api.live_ev import PREV_TABLE, T60_VERSION, read_live_ev
from horseracing_api.live_roi import TABLE

T30_VERSION = getattr(limited, "T30_VERSION", None)
needs_t30 = pytest.mark.skipif(T30_VERSION is None, reason="226 の 30 分前の読み取りが無い版")

DAY = dt.date(2026, 12, 19)
RACE = "202606050501"
HORSES = [1, 2, 3, 4, 5]
F = [0.10, -0.20, 0.30, 0.00, -0.40]  # 補正 f(本物の値ではない)
KIJUN = [2.5, 4.0, 8.0, 15.0, 30.0]  # 前日の基準オッズ
A, B = 1.146440014939373, 1.414726273344679
REC = {
    "since": "2026-12-19",
    "bets": 0,
    "hits": 0,
    "stake": 0.0,
    "pnl": 0.0,
    "pending": 0,
    "roi": None,
}
POST = "2026-12-19T10:05+09:00"


def _ev(f, odds):
    e = [math.exp(x) for x in f]
    s = math.fsum(x / o for x, o in zip(e, odds, strict=True))
    return [x / s for x in e]


def _softmax(u):
    m = max(u)
    e = [math.exp(x - m) for x in u]
    return [x / sum(e) for x in e]


def _roots(tmp_path):
    r = {k: tmp_path / k for k in ("tyb", "t30", "t60", "prev", "models")}
    for p in r.values():
        p.mkdir()
    (r["models"] / "2026").mkdir()
    (r["models"] / "2026" / "coef.json").write_text(json.dumps({"year": 2026, "a": A, "b": B}))
    return r


def _write_prev(r, horses=HORSES, f=F, integrity=()):
    st = {
        "version": "timed-v1",
        "heartbeat": "2026-12-18T23:40:00+09:00",
        "integrity": list(integrity),
        "display": True,
        "record": REC,
        "time_point": "prev",
    }
    (r["prev"] / "state.json").write_text(json.dumps(st))
    inv = [1 / o for o in KIJUN[: len(horses)]]
    lq = [math.log(x / sum(inv)) for x in inv]
    p = _softmax([A * q + B * x for q, x in zip(lq, f, strict=True)])  # timed-v1 の p(較正つき)
    row = {
        "race_id": RACE,
        "status": "OK",
        "version": "timed-v1",
        "date": DAY.isoformat(),
        "time_point": "prev",
        "post_at": POST,
        "decided_at": "2026-12-18T23:31:00+09:00",
        "horses": horses,
        "O": KIJUN[: len(horses)],
        "p": p,
        "r": [1.0] * len(horses),
        "ev": p,
        "pick": None,
    }
    pub = {
        "race_id": RACE,
        "status": "PUBLISHED",
        "version": "timed-v1",
        "date": DAY.isoformat(),
        "published_at": "2026-12-18T23:35:00+09:00",
        "published_before_post": True,
        "time_point": "prev",
    }
    d = r["prev"] / DAY.isoformat()
    d.mkdir(exist_ok=True)
    (d / "decisions.jsonl").write_text(json.dumps(row) + "\n")
    (d / "published.jsonl").write_text(json.dumps(pub) + "\n")


def _write_limited(root, version, f, odds, decided="2026-12-19T09:40:00+09:00", heartbeat=None):
    st = {
        "version": version,
        "heartbeat": heartbeat or decided,
        "integrity": [],
        "display": True,
        "record": REC,
    }
    (root / "state.json").write_text(json.dumps(st))
    ev = _ev(f, odds)
    p = [e / o for e, o in zip(ev, odds, strict=True)]
    at = (dt.datetime.fromisoformat(decided) - dt.timedelta(seconds=30)).isoformat()
    row = {
        "race_id": RACE,
        "status": "OK",
        "version": version,
        "date": DAY.isoformat(),
        "post_at": POST,
        "decided_at": decided,
        "horses": HORSES,
        "odds": odds,
        "p": p,
        "ev": ev,
        ("tyb_acquired_at" if version == VERSION else "odds_observed_at"): at,
        "candidates": [n for n, e in zip(HORSES, ev, strict=True) if e > 1.0],
    }
    pub = {
        "race_id": RACE,
        "status": "PUBLISHED",
        "version": version,
        "date": DAY.isoformat(),
        "published_at": decided,
        "published_before_post": True,
    }
    d = root / DAY.isoformat()
    d.mkdir(exist_ok=True)
    (d / "decisions.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(pub) + "\n")


def _none():
    return CurrentOdds(observed_at=None, odds={n: None for n in HORSES})


def _at(h, m):
    return dt.datetime(2026, 12, 19, h, m, tzinfo=JST)


def test_prev_alone_gives_ev_at_kijun_odds_without_ab(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    out = read_live_ev(RACE, DAY, _none(), _at(8, 0), r)
    assert out.status == "available" and out.stage == "prev" and out.odds_source == "kijun"
    # a・b の較正は戻して外し、softmax(log q + f) × 基準オッズ で出す
    want = _ev(F, KIJUN)
    assert max(abs(h.ev - w) for h, w in zip(out.horses, want, strict=True)) < 1e-12
    assert out.bands == PREV_TABLE.bands
    assert [s.stage for s in out.skipped] == ["tyb", "t30", "t60"]


def test_prev_with_current_odds_and_a_scratch(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    cur = CurrentOdds(observed_at=_at(9, 0), odds={1: 2.2, 2: 4.5, 3: 7.0, 5: 25.0})  # 4 番が取消
    out = read_live_ev(RACE, DAY, cur, _at(9, 1), r)
    assert out.odds_source == "current" and out.odds_at == _at(9, 0) and out.excluded == [4]
    want = _ev([F[0], F[1], F[2], F[4]], [2.2, 4.5, 7.0, 25.0])
    assert [h.horse_number for h in out.horses] == [1, 2, 3, 5]
    assert max(abs(h.ev - w) for h, w in zip(out.horses, want, strict=True)) < 1e-12
    assert all(abs(h.p * h.odds - h.ev) < 1e-12 for h in out.horses)


@needs_t30
def test_newer_stage_wins_and_uses_current_odds(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    f30 = [0.2, 0.1, -0.1, 0.0, 0.3]
    _write_limited(
        r["t30"],
        T30_VERSION,
        f30,
        [2.4, 4.2, 7.5, 16.0, 28.0],
        "2026-12-19T09:35:00+09:00",
        heartbeat="2026-12-19T09:45:00+09:00",
    )
    cur = CurrentOdds(observed_at=_at(9, 45), odds={1: 2.3, 2: 4.4, 3: 7.1, 4: 17.0, 5: 29.0})
    out = read_live_ev(RACE, DAY, cur, _at(9, 46), r)
    assert out.stage == "t30" and out.odds_source == "current"
    want = _ev(f30, [2.3, 4.4, 7.1, 17.0, 29.0])
    assert max(abs(h.ev - w) for h, w in zip(out.horses, want, strict=True)) < 1e-12
    assert out.bands == TABLE.bands
    ftyb = [0.0, 0.0, 0.5, 0.0, 0.0]
    _write_limited(
        r["tyb"], VERSION, ftyb, [2.3, 4.4, 7.1, 17.0, 29.0], "2026-12-19T09:50:00+09:00"
    )
    out = read_live_ev(RACE, DAY, cur, _at(9, 51), r)
    # 判断のオッズ(9:49:30)より前の DB のオッズは使わない
    assert out.stage == "tyb" and out.odds_source == "decision"


def test_odds_after_post_are_not_used(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    cur = CurrentOdds(observed_at=_at(10, 10), odds={1: 2.2, 2: 4.5, 3: 7.0, 4: 14.0, 5: 25.0})
    out = read_live_ev(RACE, DAY, cur, _at(10, 30), r)
    assert out.odds_source == "kijun"


def test_missing_current_odds_fall_back(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    cur = CurrentOdds(observed_at=_at(9, 0), odds={1: 2.2, 2: None, 3: 7.0, 4: 14.0, 5: 25.0})
    assert read_live_ev(RACE, DAY, cur, _at(9, 1), r).odds_source == "kijun"


def test_new_horse_in_field_is_field_changed(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    cur = CurrentOdds(observed_at=_at(9, 0), odds={**{n: 3.0 for n in HORSES}, 6: 9.0})
    out = read_live_ev(RACE, DAY, cur, _at(9, 1), r)
    assert out.status == "unavailable" and out.reason == "field_changed" and out.horses == []


def test_nothing_decided(tmp_path):
    out = read_live_ev(RACE, DAY, _none(), _at(8, 0), _roots(tmp_path))
    assert out.status == "unavailable" and out.reason == "not_decided"
    assert [s.reason for s in out.skipped] == ["unavailable"] * 4


def test_prev_integrity_stop_and_missing_year(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r, integrity=["SHA:x"])
    assert read_live_ev(RACE, DAY, _none(), _at(8, 0), r).status == "unavailable"
    _write_prev(r)
    (r["models"] / "2026" / "coef.json").unlink()
    out = read_live_ev(RACE, DAY, _none(), _at(8, 0), r)
    assert out.status == "unavailable" and out.skipped[-1].reason == "no_model_for_year"


def test_prev_broken_p_is_invalid(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    p = r["prev"] / DAY.isoformat() / "decisions.jsonl"
    row = json.loads(p.read_text())
    row["p"][0] += 0.1
    p.write_text(json.dumps(row) + "\n")
    out = read_live_ev(RACE, DAY, _none(), _at(8, 0), r)
    assert out.skipped[-1].reason == "invalid_file"


def test_t60_is_used_between_prev_and_t30(tmp_path):
    r = _roots(tmp_path)
    _write_prev(r)
    f60 = [0.3, -0.1, 0.0, 0.2, -0.2]
    _write_limited(
        r["t60"],
        T60_VERSION,
        f60,
        [2.4, 4.2, 7.5, 16.0, 28.0],
        "2026-12-19T09:06:00+09:00",
        heartbeat="2026-12-19T09:10:00+09:00",
    )
    cur = CurrentOdds(observed_at=_at(9, 8), odds={1: 2.3, 2: 4.4, 3: 7.1, 4: 17.0, 5: 29.0})
    out = read_live_ev(RACE, DAY, cur, _at(9, 10), r)
    assert out.stage == "t60" and out.odds_source == "current" and out.bands == TABLE.bands
    want = _ev(f60, [2.3, 4.4, 7.1, 17.0, 29.0])
    assert max(abs(h.ev - w) for h, w in zip(out.horses, want, strict=True)) < 1e-12
    # 監視が 10 分を超えて止まれば、前日の補正に戻る
    out = read_live_ev(RACE, DAY, cur, _at(9, 21), r)
    assert out.stage == "prev" and [s.reason for s in out.skipped][-1] == "unavailable"


def test_t60_rejects_other_version_rows(tmp_path):
    r = _roots(tmp_path)
    _write_limited(r["t60"], T60_VERSION, F, KIJUN, "2026-12-19T09:06:00+09:00")
    p = r["t60"] / DAY.isoformat() / "decisions.jsonl"
    p.write_text(p.read_text().replace(T60_VERSION, "limited-t30-v1", 1))
    out = read_live_ev(RACE, DAY, _none(), _at(9, 7), r)
    assert out.status == "unavailable" and out.skipped[2].reason == "invalid_file"
