"""222 §11: 複勝の期待値 1.2 以上の参考(判断に使った版の複勝オッズを読む)。"""

import hashlib
import io
import itertools
import json
import math
import zipfile
from pathlib import Path

import pytest

from horseracing_api import live_roi, live_roi_place
from horseracing_api.limited import read_limited
from tests.unit.test_live_roi import DAY, HORSES, ODDS, read, values, write

KEY = "06265411"  # RACE = 2026 年・場 06・5 回・4 日・11R


def record(num, win, place, *, key=KEY, cancelled=False) -> bytes:
    d = bytearray(b" " * live_roi_place.RECORD)
    d[0:8] = key.encode()
    d[8:10] = f"{num:02d}".encode()
    d[47:48] = b"1" if cancelled else b"0"
    d[72:78] = (b" " * 6) if win is None else f"{win:6.1f}".encode()
    d[78:84] = (b" " * 6) if place is None else f"{place:6.1f}".encode()
    return bytes(d)


def blob(records, *, member="TYB261219.txt") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(member, b"".join(r + b"\r\n" for r in records))
    return buf.getvalue()


PLACE = [1.1, 1.6, 3.4, 2.0, 5.0]  # 3 番(期待値 1.2 以上)だけが参考の帯に入るように選ぶ


def put(tmp_path, monkeypatch, raw: bytes, *, sha=None, where="own") -> str:
    sha = sha or hashlib.sha256(raw).hexdigest()
    own, store = tmp_path / "own", tmp_path / "store"
    path = own / DAY.isoformat() / "blobs" / f"{sha}.zip" if where == "own" else store / sha
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    monkeypatch.setattr(live_roi_place, "OWN_DIR", own)
    monkeypatch.setattr(live_roi_place, "STORE_DIR", store)
    return sha


def field(win=ODDS, place=PLACE, extra=()):
    return [record(n, w, q) for n, w, q in zip(HORSES, win, place, strict=True)] + list(extra)


def test_table_matches_the_research_output():
    t = live_roi_place.TABLE
    source = Path(__file__).parents[3] / t.source
    assert hashlib.sha256(source.read_bytes()).hexdigest() == t.source_sha256
    rep = json.loads(source.read_text())
    assert [b.roi for b in t.bands] == [x["roi"] for x in rep["ev"].values()]
    assert [b.roi_lower95 for b in t.bands] == [x["lower95"] for x in rep["ev"].values()]
    assert t.model == "limited-v1"
    # 画面に出すのは利用者の決定どおり 1.2 以上だけ(表の「過去 90% 以上」の印は 0.9 から付く)
    assert live_roi_place.SHOWN_FROM == t.bands[-1].lower == 1.2
    assert [b.lower for b in t.bands if b.reference] == [0.9, 1.0, 1.1, 1.2]
    # 注記の数字も表と合う
    assert f"{t.bands[-1].roi:.0%}" in live_roi_place.NOTES[0]
    assert (f"{t.bands[3].roi:.0%}"[:2], f"{t.bands[5].roi:.0%}") == ("92", "99%")
    assert t.bands[-1].upper is None


def harville(p, places):
    """順列を全部数える(式の独立な確認)。"""
    n, out = len(p), [0.0] * len(p)
    for perm in itertools.permutations(range(n), places):
        q, left = 1.0, 1.0
        for i in perm:
            q *= p[i] / left
            left -= p[i]
        for i in perm:
            out[i] += q
    return out


@pytest.mark.parametrize("n", [5, 7, 8, 10])
def test_place_prob_matches_enumeration(n):
    w = [math.exp(0.3 * i) for i in range(n)]
    p = [x / sum(w) for x in w]
    three = n >= 8
    got = live_roi_place.place_prob(p, three)
    assert got == pytest.approx(harville(p, 3 if three else 2), rel=1e-12)
    assert math.fsum(got) == pytest.approx(3 if three else 2, abs=1e-12)


@pytest.mark.parametrize(("race", "key"), [
    ("202606050411", "06265411"), ("202605011001", "05261a01"), ("199901010112", "01991112")])
def test_race_key(race, key):
    assert live_roi_place.race_key(race) == key


def expected():
    p, _ = values(ODDS)
    pp = live_roi_place.place_prob(p, False)  # 5 頭 → 2 着まで
    return {n: (q, q * o) for n, q, o in zip(HORSES, pp, PLACE, strict=True)}


def test_only_ev_from_1_2_is_returned(tmp_path, monkeypatch):
    sha = put(tmp_path, monkeypatch, blob(field(extra=[record(9, None, None, cancelled=True)])))
    write(tmp_path, tyb_raw_sha256=sha)
    r = read(tmp_path)
    exp = expected()
    assert r.place_reason is None
    assert [h.horse_number for h in r.place] == [n for n, (_, e) in exp.items() if e >= 1.2] == [3]
    h = r.place[0]
    assert (h.place_p, h.ev, h.place_odds_low) == (exp[3][0], exp[3][1], 3.4)
    band = live_roi.band_for(h.ev, live_roi_place.TABLE)
    assert (h.past_roi, h.past_roi_lower95, h.past_roi_since_2019) == (
        band.roi, band.roi_lower95, band.roi_since_2019)
    assert r.place_bands == live_roi_place.TABLE.bands and r.place_notes == live_roi_place.NOTES
    # 一覧にも同じ値
    d = read_limited(DAY, tmp_path, r.heartbeat).decisions[0]
    assert d.place == r.place and d.place_reason is None


def test_store_blob_is_used_when_own_is_missing(tmp_path, monkeypatch):
    sha = put(tmp_path, monkeypatch, blob(field()), where="store")
    write(tmp_path, tyb_raw_sha256=sha)
    assert [h.horse_number for h in read(tmp_path).place] == [3]


@pytest.mark.parametrize(("case", "reason"), [
    ("missing_file", "tyb_unavailable"),
    ("sha_differs", "tyb_unavailable"),
    ("no_sha_in_row", "tyb_unavailable"),
    ("win_odds_differ", "tyb_mismatch"),
    ("extra_horse", "tyb_mismatch"),
    ("horse_missing", "tyb_mismatch"),
    ("place_missing", "place_odds_missing"),
    ("place_below_one", "place_odds_missing"),
    ("bad_record_length", "tyb_unavailable"),
    ("two_members", "tyb_unavailable"),
])
def test_place_is_withheld_but_win_is_kept(tmp_path, monkeypatch, case, reason):
    recs = field()
    over = {}
    if case == "win_odds_differ":
        recs = field(win=[2.0, 4.5, 9.1, 14.0, 40.0])
    elif case == "extra_horse":
        recs = field(extra=[record(9, 30.0, 6.0)])
    elif case == "horse_missing":
        recs = recs[:-1]
    elif case == "place_missing":
        recs = field(place=[1.1, 1.6, None, 2.0, 5.0])
    elif case == "place_below_one":
        recs = field(place=[1.1, 1.6, 0.0, 2.0, 5.0])
    elif case == "bad_record_length":
        recs = recs + [b"x" * 10]
    raw = blob(recs)
    if case == "two_members":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("TYB261219.txt", b"")
            z.writestr("TYB261219_2.txt", b"")
        raw = buf.getvalue()
    sha = put(tmp_path, monkeypatch, raw, sha="0" * 64 if case == "sha_differs" else None)
    if case == "missing_file":
        sha = "f" * 64
    if case != "no_sha_in_row":
        over["tyb_raw_sha256"] = sha
    write(tmp_path, **over)
    r = read(tmp_path)
    assert r.status == "available" and len(r.horses) == len(HORSES)
    assert (r.place, r.place_reason) == ([], reason)
