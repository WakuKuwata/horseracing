"""222: 発走の数十分前の期待値ごとの過去の回収率(レースごとの読み取り)。"""

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import pytest

from horseracing_api import live_roi
from horseracing_api.limited import JST, VERSION, CurrentOdds, read_limited, read_limited_race

DAY = dt.date(2026, 12, 19)
RACE = "202606050411"
POST = dt.datetime(2026, 12, 19, 15, 25, tzinfo=JST)
NOW = POST - dt.timedelta(minutes=5)
TYB = POST - dt.timedelta(minutes=12)
F = [0.3, 0.1, 0.4, 0.2, -0.6]
HORSES = [1, 2, 3, 5, 8]
ODDS = [2.0, 4.5, 9.0, 14.0, 40.0]


def values(odds):
    """補正 f とオッズから、直前の型と同じ式で期待値と勝率を作る。"""
    total = sum(math.exp(f) / o for f, o in zip(F, odds, strict=True))
    ev = [math.exp(f) / total for f in F]
    return [e / o for e, o in zip(ev, odds, strict=True)], ev


def write(tmp_path, *, published=True, state=None, **over):
    p, ev = values(ODDS)
    row = {"race_id": RACE, "status": "OK", "version": VERSION, "date": DAY.isoformat(),
           "post_at": POST.isoformat(), "decided_at": (TYB + dt.timedelta(seconds=50)).isoformat(),
           "tyb_acquired_at": TYB.isoformat(), "horses": HORSES, "odds": ODDS, "p": p, "ev": ev,
           "candidates": [n for n, e in zip(HORSES, ev, strict=True) if e > 1.0], **over}
    pub = {"race_id": RACE, "status": "PUBLISHED", "version": VERSION, "date": DAY.isoformat(),
           "published_at": (TYB + dt.timedelta(seconds=52)).isoformat(),
           "published_before_post": published}
    (tmp_path / "state.json").write_text(json.dumps({
        "version": VERSION, "heartbeat": NOW.isoformat(), "integrity": [], "display": True,
        "record": {"since": "2026-12-19", "bets": 0, "hits": 0, "stake": 0.0, "pnl": 0.0,
                   "pending": 0, "roi": None}, **(state or {})}))
    (tmp_path / DAY.isoformat()).mkdir(exist_ok=True)
    (tmp_path / DAY.isoformat() / "decisions.jsonl").write_text(
        json.dumps(row) + "\n" + json.dumps(pub) + "\n")


def quote(odds=None, at=NOW - dt.timedelta(minutes=2), horses=HORSES):
    return CurrentOdds(observed_at=at, odds=dict(zip(horses, odds or ODDS, strict=True)))


def read(tmp_path, current=None, now=NOW, race=RACE):
    return read_limited_race(race, DAY, current or quote(), tmp_path, now)


def test_table_matches_the_research_output():
    t = live_roi.TABLE
    source = Path(__file__).parents[3] / t.source
    assert hashlib.sha256(source.read_bytes()).hexdigest() == t.source_sha256
    rep = json.loads(source.read_text())
    assert [b.roi for b in t.bands] == [x["roi"] for x in rep["ev"].values()]
    assert [b.roi_since_2019 for b in t.bands] == [
        x["period"]["2019-2026"]["roi"] for x in rep["ev"].values()]
    assert [b.reference for b in t.bands] == [x["reference"] for x in rep["ev"].values()]
    assert t.model == VERSION  # 型が変わったら、表を作り直すまで使えない
    # 帯は隙間なくつながり、注記の 72% も表と合う
    assert t.bands[0].lower == 0 and t.bands[-1].upper is None
    assert all(a.upper == b.lower for a, b in zip(t.bands, t.bands[1:], strict=False))
    assert f"{t.all_horses_roi:.0%}" in live_roi.NOTES[0]


@pytest.mark.parametrize(("ev", "lower"), [
    (0.0, 0.0), (0.6999, 0.0), (0.7, 0.7), (0.8999, 0.8), (0.9, 0.9), (0.9999, 0.9),
    (1.0, 1.0), (1.1, 1.1), (1.2, 1.2), (9.0, 1.2)])
def test_band_boundaries(ev, lower):
    band = live_roi.band_for(ev)
    assert band.lower == lower and band.reference == (lower >= 0.9)


@pytest.mark.parametrize("ev", [float("nan"), float("inf"), -0.1])
def test_band_rejects_invalid_ev(ev):
    with pytest.raises(ValueError):
        live_roi.band_for(ev)


def test_ev_at_new_odds_equals_recomputation_from_the_model():
    new = [1.7, 5.2, 12.0, 11.0, 55.0]
    got = live_roi.ev_at_odds(values(ODDS)[1], new)
    assert got == pytest.approx(values(new)[1], rel=1e-12)
    # オッズを全部同じ倍率にすると、期待値も同じ倍率になるだけで並びは同じ
    assert live_roi.ev_at_odds(got, [3 * o for o in new]) == pytest.approx([3 * e for e in got])


def test_race_shows_recorded_and_current_values_separately(tmp_path):
    write(tmp_path)
    new = [2.2, 4.5, 7.5, 16.0, 38.0]
    r = read(tmp_path, quote(new))
    assert r.status == "available" and r.reason is None and r.current_reason is None
    assert [h.horse_number for h in r.horses] == [h.horse_number for h in r.current] == HORSES
    assert [h.ev for h in r.horses] == values(ODDS)[1]
    assert [h.odds for h in r.horses] == ODDS and r.odds_at == TYB
    assert [h.ev for h in r.current] == pytest.approx(values(new)[1])
    assert [h.p for h in r.current] == pytest.approx(values(new)[0])
    assert r.current_at == NOW - dt.timedelta(minutes=2)
    assert all(h.past_roi == live_roi.band_for(h.ev).roi for h in [*r.horses, *r.current])
    assert [h.volatile for h in r.horses] == [False, False, False, False, True]
    assert len(r.bands) == 7 and r.notes == live_roi.NOTES


@pytest.mark.parametrize(("current", "now", "reason"), [
    (quote(at=None), NOW, "no_newer_odds"),
    (quote(at=TYB), NOW, "no_newer_odds"),  # 判断に使ったオッズより後でなければ使わない
    (quote(at=NOW + dt.timedelta(minutes=2)), NOW, "no_newer_odds"),  # 未来の時刻
    (quote([2.0, None, 9.0, 14.0, 40.0]), NOW, "odds_missing"),
    (quote([2.0, 0.0, 9.0, 14.0, 40.0]), NOW, "odds_missing"),
    (quote(ODDS[:4], horses=HORSES[:4]), NOW, "field_changed"),
    (quote(horses=[1, 2, 3, 5, 0]), NOW, "field_changed"),
    (quote(), POST, "after_post"),
    (quote(at=POST + dt.timedelta(hours=1)), POST + dt.timedelta(hours=2), "after_post"),
])
def test_current_value_is_withheld(tmp_path, current, now, reason):
    write(tmp_path, state={"heartbeat": now.isoformat()})
    r = read(tmp_path, current, now)
    assert r.status == "available" and r.current_reason == reason
    assert r.current == [] and r.current_at is None
    assert len(r.horses) == 5  # 判断のときの値は残る


@pytest.mark.parametrize(("over", "reason"), [
    ({"state": {"integrity": ["SHA:x"], "display": False}}, "integrity_failed"),
    ({"state": {"heartbeat": (NOW - dt.timedelta(minutes=11)).isoformat()}}, "stale"),
    ({"published": False}, "not_decided"),
    ({"p": [0.2, 0.2, 0.2, 0.2, 0.1]}, "invalid_file"),  # 期待値 = 勝率 × オッズ にならない行
    ({"horses": [1, 2, 3, 5, 5]}, "invalid_file"),
])
def test_stop_conditions_return_no_horses(tmp_path, over, reason):
    write(tmp_path, **over)
    r = read(tmp_path)
    assert r.status == "unavailable" and r.reason == reason
    assert r.horses == [] and r.current == [] and r.notes


def test_unknown_race_and_missing_state(tmp_path):
    assert read(tmp_path).reason == "not_generated"
    write(tmp_path)
    assert read(tmp_path, race="202606050412").reason == "not_decided"


def test_list_adds_near_horses_without_changing_candidates(tmp_path):
    write(tmp_path)
    d = read_limited(DAY, tmp_path, NOW).decisions[0]
    ev = dict(zip(HORSES, values(ODDS)[1], strict=True))
    assert [c.horse_number for c in d.candidates] == [n for n in HORSES if ev[n] > 1.0]
    assert [c.horse_number for c in d.near] == [n for n in HORSES if 0.9 <= ev[n] <= 1.0]
    assert d.near and d.candidates  # 両方の場合を確かめている
    assert d.near[0].past_roi == live_roi.band_for(0.95).roi
