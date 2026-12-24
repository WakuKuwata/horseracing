"""entry.py(出走条件 24 列と、市場の見込みとの差の実績 21 列)の単体テスト。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_entry.py -q
"""
from __future__ import annotations

import datetime as dt
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entry as EN
import years as Y

DAY = dt.date(2027, 1, 24)
R1, R2, R3 = "202706010101", "202706010601", "202706010801"


def kyi(race, horse, day, n=1, jockey="J1", carried="550", **k):
    return {**dict.fromkeys(EN.C.TEXT, ""), "race_id": race, "horse_id": horse, "day": pd.Timestamp(day), "horse_number": float(n), "frame": "1", "carried": carried,
            "jockey": jockey, "trainer": "T1", "owner": "O1", "shutoku": "400", "earned": "100", "aff": "栗東", **k}


def sed(race, horse, day, n, finish, odds, **k):
    return {"race_id": race, "horse_id": horse, "race_date": pd.Timestamp(day), "horse_number": float(n), "distance": 1600.0, "track_code": 1.0, "finish_order": float(finish),
            "odds": odds, "popularity": float(n), "jockey": "J1", "trainer": "T1", **k}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """馬 a: 前年の 12/20 と、年内の 1/5・1/17(ちょうど 7 日前)に出走。馬 b: 初出走。"""
    b = Y.staged(2027, tmp_path)
    b.table.mkdir(parents=True)
    p = EN.paths(b)
    old = pd.DataFrame([kyi("202606010101", "a", "2026-12-20", jockey="J9"), kyi("202606010101", "z", "2026-12-20", n=2)])
    old.to_parquet(p["kyi"], index=False)
    s = pd.DataFrame([sed("202606010101", "a", "2026-12-20", 1, 1, 2.0, jockey="J9"), sed("202606010101", "z", "2026-12-20", 2, 2, 2.0)])
    EN.runs(s, old, EN.C.side_a(old).a_rest_days).to_parquet(p["runs"], index=False)
    pd.DataFrame({"x": [1]}).to_parquet(p["rows"])
    days = {dt.date(2027, 1, 5): pd.DataFrame([kyi(R1, "a", "2027-01-05"), kyi(R1, "z", "2027-01-05", n=2)]),
            dt.date(2027, 1, 17): pd.DataFrame([kyi(R2, "a", "2027-01-17", jockey="J2"), kyi(R2, "z", "2027-01-17", n=2)]),
            DAY: pd.DataFrame([kyi(R3, "a", DAY, jockey="J1", carried="570", prev="1234567820270117"), kyi(R3, "b", DAY, n=2)])}
    monkeypatch.setattr(EN, "meeting_days", lambda s, e: [d for d in days if s <= d <= e])
    monkeypatch.setattr(EN, "kyi_body", lambda d: b"x" if d in days else None)
    monkeypatch.setattr(EN, "kyi_rows", lambda d, body: days[d])
    files = {dt.date(2027, 1, 5): pd.DataFrame([sed(R1, "a", "2027-01-05", 1, 2, 4.0), sed(R1, "z", "2027-01-05", 2, 1, 4.0 / 3)]),
             dt.date(2027, 1, 17): pd.DataFrame([sed(R2, "a", "2027-01-17", 1, 2, 2.0), sed(R2, "z", "2027-01-17", 2, 1, 2.0)])}
    monkeypatch.setattr(EN.FL, "files", lambda s, e: [(d, Path(str(d))) for d in files if s <= d <= e])
    monkeypatch.setattr(EN, "_read", lambda kind, d, path=None: files[d])
    want = {"columns": EN.COLS, **{f"{k}_sha256": EN.MR.sha(p[k]) for k in ("kyi", "runs")}}
    feats = pd.DataFrame({"race_id": R3, "horse_id": ["a", "b"], "distance": 1600, "track_type": "芝"})
    return b, want, feats, days, p


def test_joins_the_sealed_tables_with_the_files_of_this_year(world):
    b, want, feats, _, _ = world
    x, info = EN.attach(feats, DAY, b, want)
    a, n = x.iloc[0], x.iloc[1]
    assert (a.a_jockey_change, a.a_jockey_return, a.a_carried_chg, a.a_rest_days) == (1, 1, 2, 7)
    assert np.isclose(a.b_horse_exc, (1 - (0.5 + 0.25 + 0.5)) / (3 + 5)) and info["sed_days"] == 2  # 12/20 勝ち・1/5 負け・1/17 負け
    assert np.isnan(n.a_jockey_change) and n.b_horse_n == 0 and np.isnan(n.b_horse_exc)
    assert list(x.columns[-45:]) == EN.COLS


def test_the_first_day_of_the_year_has_no_runs_to_add(world):
    b, want, feats, days, _ = world
    day = dt.date(2027, 1, 4)
    days[day] = days[DAY].assign(day=pd.Timestamp(day))
    x, info = EN.attach(feats.astype({"race_id": object, "horse_id": object}), day, b, want)  # 本番の当日の特徴は object
    assert info["sed_days"] == 0 and np.isclose(x.b_horse_exc[0], 0.5 / (1 + 5)) and x.a_carried_chg[0] == 2


def test_results_newer_than_a_week_are_not_read(world, monkeypatch):
    b, want, feats, days, _ = world
    day = dt.date(2027, 1, 23)
    days[day] = days[DAY].assign(day=pd.Timestamp(day))
    x, info = EN.attach(feats, day, b, want)
    assert info["sed_days"] == 1 and np.isclose(x.b_horse_exc[0], (1 - 0.75) / (2 + 5)) and x.a_jockey_return[0] == 1  # 出走表の側は 1/17 も読む


def test_a_missing_entry_within_a_week_blanks_only_the_horses_that_ran(world, monkeypatch):
    b, want, feats, days, _ = world
    body = EN.kyi_body
    monkeypatch.setattr(EN.FL, "files", lambda s, e: [])
    monkeypatch.setattr(EN, "meeting_days", lambda s, e: [dt.date(2027, 1, 5), dt.date(2027, 1, 18)])
    monkeypatch.setattr(EN, "kyi_body", lambda d: None if d == dt.date(2027, 1, 18) else body(d))
    days[DAY].loc[0, "prev"] = "1234567820270118"
    x, info = EN.attach(feats, DAY, b, want)
    assert x.loc[0, EN.AGAINST_PREVIOUS].isna().all() and x.loc[0, "a_carried"] == 57 and x.loc[0, "a_rest_days"] == 6
    assert info["missing_days"] == ["2027-01-18"] and info["horses_without_previous"] == 1


def test_a_missing_entry_older_than_a_week_stops(world, monkeypatch):
    b, want, feats, _, _ = world
    monkeypatch.setattr(EN, "meeting_days", lambda s, e: [dt.date(2027, 1, 17)])
    monkeypatch.setattr(EN, "kyi_body", lambda d: b"x" if d == DAY else None)
    with pytest.raises(ValueError, match="ENTRY_KYI_MISSING:2027-01-17"):
        EN.attach(feats, DAY, b, want)


def test_changed_tables_stop(world):
    b, want, feats, _, p = world
    pd.DataFrame({"x": [1]}).to_parquet(p["runs"])
    with pytest.raises(ValueError, match="ENTRY_FILES_CHANGED"):
        EN.attach(feats, DAY, b, want)


def test_todays_entry_must_exist(world, monkeypatch):
    b, want, feats, _, _ = world
    monkeypatch.setattr(EN, "kyi_body", lambda d: None)
    with pytest.raises(ValueError, match="KYI_MISSING"):
        EN.attach(feats, DAY, b, want)


def test_a_race_without_a_winner_or_odds_is_not_a_record():
    k = pd.DataFrame([kyi(r, h, "2027-01-05", n=i) for r in (R1, R2) for i, h in enumerate("xy", 1)])
    s = pd.DataFrame([sed(R1, "x", "2027-01-05", 1, 1, np.nan), sed(R1, "y", "2027-01-05", 2, 2, 2.0), sed(R2, "x", "2027-01-05", 1, 2, 2.0), sed(R2, "y", "2027-01-05", 2, 3, 2.0)])
    assert len(EN.runs(s, k, EN.C.side_a(k).a_rest_days)) == 0


def test_meeting_days_include_days_not_fetched_yet(tmp_path, monkeypatch):
    con = sqlite3.connect(tmp_path / "catalog.sqlite3")
    con.execute("create table targets(kind,variant,day,outcome,receipt_sha)")
    con.executemany("insert into targets values(?,?,?,?,?)", [("KYI", "daily", "2027-01-11", None, None), ("SED", "daily", "2027-01-12", None, None), ("KYI", "daily", "2027-02-01", None, None)])
    con.commit()
    monkeypatch.setattr(EN.MR, "ARCHIVE", tmp_path)
    monkeypatch.setattr(EN.D, "formal_sed_after_history", lambda e: [])
    got = EN.meeting_days(dt.date(2027, 1, 1), dt.date(2027, 1, 20))
    assert got == [dt.date(2027, 1, 11)] and EN._from_archive(dt.date(2027, 1, 11)) is None


def test_columns_leave_out_the_stable_rank():
    assert len(EN.COLS) == 45 and "a_stable_rank" not in EN.COLS and EN.COLS[-1] == "b_horse_support3"
    assert not EN.on(Y.staged(2025)) and EN.on(Y.staged(2026)) and EN.on(Y.staged(2027))
