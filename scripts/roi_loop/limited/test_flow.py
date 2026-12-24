"""flow.py(過去走の流れの 18 列)の単体テスト。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_flow.py -q
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow as FL
import years as Y

DAY = dt.date(2026, 12, 5)


def _formal(tmp_path, *, sed=b"A" * 10, inside=None, srb=b"S"):
    d = tmp_path / "attempts/x"
    d.mkdir(parents=True)
    (d / "SED261205.txt").write_bytes(sed)
    if inside is not False:
        with zipfile.ZipFile(d / "archive.zip", "w") as z:
            z.writestr("SED261205.txt", sed if inside is None else inside)
            if srb is not None:
                z.writestr("SRB261205.txt", srb)
    return d / "SED261205.txt"


def test_pair_reads_the_flow_file_of_the_same_archive(tmp_path):
    assert FL.pair(DAY, _formal(tmp_path)) == (b"A" * 10, b"S")


@pytest.mark.parametrize("kw,code", [({"inside": False}, "FLOW_FILE_MISSING"), ({"srb": None}, "FLOW_FILE_MISSING"),
                                     ({"inside": b"B"}, "FLOW_ARCHIVE_DIFFERS")])
def test_pair_stops_when_the_archive_is_missing_or_differs(tmp_path, kw, code):
    with pytest.raises(ValueError, match=code):
        FL.pair(DAY, _formal(tmp_path, **kw))


def test_pair_research_day_takes_the_last_version(tmp_path, monkeypatch):
    monkeypatch.setattr(FL.J, "RAW", tmp_path)
    d = tmp_path / "SRB/20261107"
    d.mkdir(parents=True)
    for i, n in enumerate(("SRB_b.txt", "SRB_a.txt")):
        (d / n).write_bytes(n.encode())
        os.utime(d / n, (1000 + i, 1000 + i))
    sed = tmp_path / "SED261107.txt"
    sed.write_bytes(b"x")
    assert FL.pair(dt.date(2026, 11, 7), sed) == (b"x", b"SRB_a.txt")


def test_only_bundles_from_2026_use_the_columns():
    assert not FL.on(Y.staged(2025)) and FL.on(Y.staged(2026)) and FL.on(Y.staged(2027))


def _rows(n_days=30, seed=0):
    rng, out = np.random.default_rng(seed), []
    for i in range(n_days):
        day = pd.Timestamp("2026-01-03") + pd.Timedelta(days=7 * i)
        for race in range(3):
            order = rng.permutation(8) + 1
            for k in range(8):
                out.append({"race_id": f"2026050{race}{i:04d}", "horse_id": f"h{(k + race * 8):02d}", "race_date": day, "venue": "05", "track": 1.0,
                            "distance": 1600.0, "finish": float(order[k]), "rank4": float(k + 1), "gap4": float(k), "lane": 0.0, "move": 0.0,
                            "raw_shape": float(rng.normal()), "ag_lane4": 0.0, "ag_straight": 0.0})
    return pd.DataFrame(out)[FL.RAW_COLS]


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    b = Y.staged(2027, tmp_path)
    b.table.mkdir(parents=True)
    r = _rows()
    r.to_parquet(FL.path(b), index=False)
    monkeypatch.setattr(FL, "files", lambda a, z: [])
    return b, r


def _feats(r):
    ids = sorted(r.horse_id.unique())
    return pd.DataFrame({"race_id": "202705010101", "horse_id": ids, "x": range(len(ids))}, index=range(5, 5 + len(ids)))


def test_attach_uses_only_runs_seven_days_before_and_keeps_rows(bundle, monkeypatch):
    b, r = bundle
    day = dt.date(2026, 7, 11)  # 7 日前の 07-04 の走まで使う
    f = _feats(r)
    late = r[r.race_date > "2026-07-04"]
    monkeypatch.setattr(FL, "files", lambda a, z: [(dt.date(2026, 7, 4), Path("x"))])
    monkeypatch.setattr(FL, "day_rows", lambda d, p: r[r.race_date == pd.Timestamp(d)])
    got, info = FL.attach(f, day, b, FL.seal(b), cut=dt.date(2026, 7, 4))
    assert len(late) and got.index.equals(f.index) and got.x.equals(f.x) and info == {"days": 1, "last": "2026-07-04", "covered": len(f)}
    want = FL.columns(f[FL.KEYS].assign(race_date=pd.Timestamp(day)), r)  # 学習表の側(後の走も入った表)と同じ値
    assert np.array_equal(got[FL.COLS].to_numpy(), want[FL.COLS].to_numpy(), equal_nan=True) and got[FL.COLS].notna().any().any()
    assert (got[FL.COLS].dtypes == "float32").all()


@pytest.mark.parametrize("kind", [object, "str"])
def test_the_first_day_of_the_year_has_no_runs_to_add(bundle, kind):
    b, r = bundle
    f = _feats(r).astype({"race_id": kind, "horse_id": kind})  # 本番の当日の特徴は object
    got, info = FL.attach(f, dt.date(2027, 1, 4), b, FL.seal(b))
    want = FL.columns(f[FL.KEYS].astype("str").assign(race_date=pd.Timestamp("2027-01-04")), pd.read_parquet(FL.path(b)))
    assert info["days"] == 0 and np.array_equal(got[FL.COLS].to_numpy(), want[FL.COLS].to_numpy(), equal_nan=True) and got[FL.COLS].notna().any().any()


def test_attach_stops_when_the_sealed_table_changed(bundle):
    b, r = bundle
    want = FL.seal(b)
    r.iloc[:-1].to_parquet(FL.path(b), index=False)
    with pytest.raises(ValueError, match="FLOW_ROWS_CHANGED"):
        FL.attach(_feats(r), dt.date(2027, 1, 4), b, want)


def test_rows_with_the_same_horse_twice_in_a_race_stop(bundle):
    _b, r = bundle
    with pytest.raises(ValueError, match="FLOW_KEYS_AMBIGUOUS"):
        FL.columns(_feats(r).assign(race_date=pd.Timestamp("2027-01-04")), pd.concat([r, r.tail(1)]))
