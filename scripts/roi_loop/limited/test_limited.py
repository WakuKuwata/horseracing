"""limited-v1 の単体テスト(DB・生ファイルを読まない部分)。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_limited.py -q
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live as L  # noqa: E402
import run as RN  # noqa: E402


@pytest.mark.parametrize("raw,want", [(b"+ 6", 6.0), (b"- 8", -8.0), (b"+14", 14.0), (b"-12", -12.0), (b"  0", 0.0),
                                      (b" 03", 3.0), (b"   ", np.nan), (b"+  ", np.nan), (b"x12", np.nan)])
def test_parse_diff(raw, want):
    got = L.parse_diff(raw)
    assert (np.isnan(got) and np.isnan(want)) or got == want


def test_parse_weight_and_record_positions():
    rec = b"X" * 88 + b"450" + b"+ 6" + b"  " + b"Y" * 30
    assert L.tyb_weights(rec) == (450.0, 6.0)
    assert np.isnan(L.parse_weight(b"   "))


def _hist(rows):
    return pd.DataFrame(rows, columns=["race_id", "horse_id", "race_date", "weight"]).assign(
        race_date=lambda d: pd.to_datetime(d.race_date))


def test_w4_matches_research_rolling():
    # 研究: shift(1).rolling(5, min_periods=1).mean()(欠損行も枠を使い、平均は欠損を無視)
    ws = [480, np.nan, 470, 490, 500, 460, 476]
    days = pd.date_range("2025-01-05", periods=len(ws), freq="14D")
    h = _hist([(f"r{i}", "h1", d, w) for i, (d, w) in enumerate(zip(days, ws))])
    expect = pd.Series(ws).shift(1).rolling(5, min_periods=1).mean().iloc[-1]
    tgt = pd.DataFrame({"race_id": ["r6"], "horse_id": ["h1"], "weight": [476.0], "weight_diff": [16.0]})
    out = L.w4(tgt, days[-1].date(), h)
    assert out.w_dev5.iloc[0] == pytest.approx(476 - expect)
    assert out.w_rate.iloc[0] == pytest.approx(16 / (476 - 16))


def test_w4_window_counts_missing_rows():
    # 直前 5 行がすべて欠損なら平均は NaN(古い行で埋めない)
    days = pd.date_range("2025-01-05", periods=7, freq="14D")
    ws = [480, 470, np.nan, np.nan, np.nan, np.nan, np.nan]
    h = _hist([(f"r{i}", "h1", d, w) for i, (d, w) in enumerate(zip(days, ws))])
    tgt = pd.DataFrame({"race_id": ["x"], "horse_id": ["h1"], "weight": [476.0], "weight_diff": [0.0]})
    assert np.isnan(L.w4(tgt, (days[-1] + pd.Timedelta(days=14)).date(), h).w_dev5.iloc[0])


def test_w4_excludes_same_day_and_future():
    h = _hist([("a", "h1", "2026-01-04", 500.0), ("b", "h1", "2026-01-10", 300.0), ("c", "h1", "2026-02-01", 700.0)])
    tgt = pd.DataFrame({"race_id": ["b"], "horse_id": ["h1"], "weight": [480.0], "weight_diff": [-20.0]})
    assert L.w4(tgt, dt.date(2026, 1, 10), h).w_dev5.iloc[0] == pytest.approx(-20.0)


def test_w4_weight_out_of_range_is_nan():
    tgt = pd.DataFrame({"race_id": ["x"], "horse_id": ["h1"], "weight": [999.0], "weight_diff": [2.0]})
    out = L.w4(tgt, dt.date(2026, 1, 10), _hist([]))
    assert np.isnan(out.weight.iloc[0]) and np.isnan(out.w_dev5.iloc[0])


def test_population_rule():
    h = pd.DataFrame({"race_id": ["a"] * 5 + ["b"] * 4 + ["c"] * 5, "horse_id": list("abcdefghijklmn"),
                      "odds": [2.0] * 4 + [0.0] + [2.0] * 9, "win_payout": [100] + [0] * 3 + [0] + [100] + [0] * 3 + [0] * 5})
    got = set(L.population(h).race_id)
    assert got == set()  # a は odds>0 で 4 頭・b は 4 頭・c は勝ち馬なし


def _out(tmp_path, days):
    for d, decisions, settles in days:
        root = tmp_path / d
        root.mkdir(parents=True)
        (root / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in decisions))
        (root / "settle.jsonl").write_text("".join(json.dumps(r) + "\n" for r in settles))
    return tmp_path


def _ok(race_id, cands, before=True, published=True):
    rows = [{"race_id": race_id, "status": "OK", "candidates": cands}]
    if published:
        rows.append({"race_id": race_id, "status": "PUBLISHED", "published_at": "x", "published_before_post": before})
    return rows


def test_record_counts_only_published_before_post(tmp_path):
    dec = _ok("r1", [1, 2]) + _ok("r2", [3], before=False) + _ok("r3", [4]) + _ok("r4", [5], published=False)
    out = _out(tmp_path, [("2026-12-19", dec,
                           [{"race_id": "r1", "bets": [{"horse": 1, "refund": False, "return": 350.0},
                                                       {"horse": 2, "refund": True, "return": 0.0}]}])])
    rec = RN.record(out, since=dt.date(2026, 12, 19))
    assert rec["bets"] == 1 and rec["return"] == 350.0 and rec["pending"] == 1  # r2 は発走後・r4 は公開の印なし
    assert rec["pnl"] == 250.0


def test_poor_record_never_stops_display(tmp_path):
    # 前向きの成績は表示の可否に使わない(採否・継続は過去データだけで決める)
    now = dt.datetime(2026, 12, 20, 10, 0, tzinfo=RN.JST)
    rec = {"since": "2026-12-19", "bets": 900, "hits": 10, "stake": 90000.0, "return": 1000.0, "pnl": -89000.0,
           "pending": 0, "roi": 0.011}
    assert RN.state(tmp_path, [], rec, now)["display"] is True


def test_cycle_fails_closed_on_error(tmp_path, monkeypatch):
    now = dt.datetime(2026, 12, 19, 12, 0, tzinfo=RN.JST)
    RN.state(tmp_path, [], RN.record(tmp_path), now)  # 直前は表示可
    assert json.loads((tmp_path / "state.json").read_text())["display"] is True
    def boom():
        raise RuntimeError("x")
    monkeypatch.setattr(RN, "integrity", boom)
    RN.cycle(now + dt.timedelta(minutes=1), tmp_path)
    assert json.loads((tmp_path / "state.json").read_text())["display"] is False


def test_settle_keeps_pending_when_row_missing(tmp_path, monkeypatch):
    import settle as ST
    root = tmp_path / "2026-12-19"
    root.mkdir()
    rows = _ok("r1", [3, 7])
    (root / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    horses = pd.DataFrame({"race_id": ["r1"] * 2, "horse_number": [3, 5], "entry_status": ["started", "started"]})
    pay = pd.DataFrame({"race_id": ["r1"], "horse_number": [3], "payout_yen": [450.0]})
    monkeypatch.setattr(ST, "results", lambda day: (horses, pay))
    assert RN.settle(dt.date(2026, 12, 19), tmp_path) == []  # 7 番の行が無い → 未精算のまま
    horses2 = pd.concat([horses, pd.DataFrame({"race_id": ["r1"], "horse_number": [7], "entry_status": ["cancelled"]})])
    monkeypatch.setattr(ST, "results", lambda day: (horses2, pay))
    got = RN.settle(dt.date(2026, 12, 19), tmp_path)
    assert got[0]["bets"] == [{"horse": 3, "refund": False, "return": 450.0}, {"horse": 7, "refund": True, "return": 0.0}]


def test_decisions_require_publication_mark(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({"race_id": "r1", "status": "OK", "candidates": [1]}) + "\n")
    assert RN.decisions(p)[0]["published_before_post"] is False


def test_integrity_detects_changed_file(tmp_path, monkeypatch):
    f = tmp_path / "x.txt"
    f.write_text("a")
    monkeypatch.setattr(RN, "ROOT", tmp_path)
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"files": {"x.txt": RN.sha(f)}}))
    assert RN.integrity(lock) == []
    f.write_text("b")
    assert RN.integrity(lock) == ["SHA:x.txt"]
    assert RN.integrity(tmp_path / "none.json") == ["LOCK_MISSING"]


def test_integrity_failure_hides_display(tmp_path):
    now = dt.datetime(2026, 12, 20, 10, 0, tzinfo=RN.JST)
    assert RN.state(tmp_path, ["SHA:x"], RN.record(tmp_path), now)["display"] is False


def test_integrity_invalid_lock(tmp_path):
    lock = tmp_path / "lock.json"
    lock.write_text("{")
    assert RN.integrity(lock) == ["LOCK_INVALID"]


def test_matrix_rejects_unknown_category():
    man = {"features": {"columns": ["sex", "a"], "dtypes": {"sex": "int8", "a": "float64"}}, "category_maps": {"sex": {"セ": 0, "牝": 1, "牡": 2}}}
    feats = pd.DataFrame({"race_id": ["r"], "horse_id": ["h"], "sex": ["?"], "a": [1.0]})
    w = pd.DataFrame({"race_id": ["r"], "horse_id": ["h"]})
    with pytest.raises(ValueError):
        L.matrix(feats, w, man)
    feats["sex"] = ["牝"]
    assert L.matrix(feats, w, man).sex.iloc[0] == 1
