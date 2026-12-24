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


# ---------- 入力の整合(UKC の欠け・2026-12-14) ----------
def _gap(missing, kyi=10):
    return {"kyi": kyi, "missing": missing, "kyi_path": "k", "kyi_sha256": "a", "ukc_path": "u", "ukc_sha256": "b"}


def test_ukc_gap_counts_kyi_horses_missing_from_ukc(monkeypatch):
    monkeypatch.setattr(RN.D, "day_file", lambda k, d: Path(f"/x/{k}"))
    monkeypatch.setattr(RN.D, "read_kyi_day", lambda p, d: pd.DataFrame({"horse_id": ["a", "b", "c", None]}))
    monkeypatch.setattr(RN.D, "read_ukc_rows", lambda p, d: pd.DataFrame({"horse_id": ["a", "z"]}))
    monkeypatch.setattr(RN, "sha", lambda p: "s")
    g = RN.ukc_gap(dt.date(2026, 12, 19))
    assert (g["kyi"], g["missing"]) == (3, 2)
    monkeypatch.setattr(RN.D, "day_file", lambda k, d: None if k == "UKC" else Path("/x/KYI"))
    assert RN.ukc_gap(dt.date(2026, 12, 19)) is None  # 未着は待つ(停止しない)


@pytest.mark.parametrize("gap,want", [(None, []), (_gap(0), []), (_gap(1), ["INPUT_UKC_INCOMPLETE:1/10"]),
                                      (_gap(0, kyi=0), ["INPUT_KYI_EMPTY"])])
def test_input_reasons(tmp_path, monkeypatch, gap, want):
    monkeypatch.setattr(RN, "ukc_gap", lambda d: gap)
    assert RN.input_reasons(dt.date(2026, 12, 19), tmp_path) == want


def test_input_reasons_skip_frozen_day(tmp_path, monkeypatch):
    (tmp_path / "morning.json").write_text("{}")
    monkeypatch.setattr(RN, "ukc_gap", lambda d: _gap(5))
    assert RN.input_reasons(dt.date(2026, 12, 19), tmp_path) == []  # 凍結後に原本が変わっても再検査しない


def test_cycle_incomplete_ukc_never_displays_and_skips_morning(tmp_path, monkeypatch):
    now = dt.datetime(2026, 12, 19, 8, 0, tzinfo=RN.JST)
    RN.state(tmp_path, [], RN.record(tmp_path), now - dt.timedelta(minutes=1))  # 直前は表示可
    seen = []
    real_state = RN.state
    monkeypatch.setattr(RN, "state", lambda *a, **k: seen.append(real_state(*a, **k)) or seen[-1])
    monkeypatch.setattr(RN, "integrity", lambda: [])
    monkeypatch.setattr(RN, "ukc_gap", lambda d: _gap(3))
    monkeypatch.setattr(RN.D, "day_file", lambda k, d: Path("/x"))
    monkeypatch.setattr(RN, "morning", lambda *a, **k: pytest.fail("morning must not run"))
    r = RN.cycle(now, tmp_path)
    assert r["display"] is False and r["integrity"] == ["INPUT_UKC_INCOMPLETE:3/10"]
    assert seen and all(s["display"] is False for s in seen)  # 途中で一瞬でも表示可を書かない
    assert not (tmp_path / "2026-12-19" / "morning.json").exists()


def test_cycle_complete_ukc_runs_morning(tmp_path, monkeypatch):
    now = dt.datetime(2026, 12, 19, 8, 0, tzinfo=RN.JST)
    called = []
    monkeypatch.setattr(RN, "integrity", lambda: [])
    monkeypatch.setattr(RN, "ukc_gap", lambda d: _gap(0))
    monkeypatch.setattr(RN.D, "day_file", lambda k, d: Path("/x"))
    monkeypatch.setattr(RN, "morning", lambda d, out: called.append(d) or {"horses": 10})
    r = RN.cycle(now, tmp_path)
    assert r["display"] is True and called == [now.date()]


def test_morning_refuses_incomplete_ukc_before_features(tmp_path, monkeypatch):
    monkeypatch.setattr(RN, "ukc_gap", lambda d: _gap(1))
    monkeypatch.setattr(RN.L, "main_features", lambda *a, **k: pytest.fail("features must not be built"))
    with pytest.raises(ValueError, match="INPUT_UKC_INCOMPLETE"):
        RN.morning(dt.date(2026, 12, 19), tmp_path)
    assert not (tmp_path / "2026-12-19" / "morning.json").exists()


def test_morning_refuses_missing_sex(tmp_path, monkeypatch):
    monkeypatch.setattr(RN.L, "manifest", lambda b: {"predict_year": b.year})  # 足す列は見ない(入力の検査だけ)
    monkeypatch.setattr(RN, "ukc_gap", lambda d: _gap(0))
    monkeypatch.setattr(RN.L, "main_features", lambda *a, **k: pd.DataFrame({"horse_id": ["a", "b"], "sex": ["牝", None]}))
    with pytest.raises(ValueError, match="INPUT_SEX_MISSING:1"):
        RN.morning(dt.date(2026, 12, 19), tmp_path)
    assert not (tmp_path / "2026-12-19" / "morning.json").exists()


def test_morning_refuses_input_changed_during_build(tmp_path, monkeypatch):
    monkeypatch.setattr(RN.L, "manifest", lambda b: {"predict_year": b.year})  # 足す列は見ない(入力の検査だけ)
    gaps = iter([_gap(0), {**_gap(0), "ukc_sha256": "changed"}])
    monkeypatch.setattr(RN, "ukc_gap", lambda d: next(gaps))
    monkeypatch.setattr(RN.L, "main_features", lambda *a, **k: pd.DataFrame({"horse_id": ["a"], "sex": ["牝"]}))
    with pytest.raises(ValueError, match="INPUT_CHANGED_DURING_MORNING"):
        RN.morning(dt.date(2026, 12, 19), tmp_path)


def test_morning_refuses_to_overwrite_frozen_day(tmp_path, monkeypatch):
    root = tmp_path / "2026-12-19"
    root.mkdir()
    (root / "morning.json").write_text("{}")
    monkeypatch.setattr(RN, "ukc_gap", lambda d: pytest.fail("must refuse first"))
    with pytest.raises(ValueError, match="MORNING_ALREADY_FROZEN"):
        RN.morning(dt.date(2026, 12, 19), tmp_path)


# ---------- 予測年の束(2026-12-14) ----------
import years as Y  # noqa: E402


def test_first_year_bundle_keeps_current_paths():
    b = Y.staged(2026)
    root = Y.ROOT / "artifacts/roi_loop/limited"
    assert (b.table, b.out, b.models) == (root / "table", root / "v1", root / "v1/models")
    assert b.manifest == Y.ROOT / "docs/roi-loop-20261211/limited-v1.json"
    assert (b.table_end, b.cut_history, b.ukc_window_end) == (dt.date(2025, 12, 31), dt.date(2026, 1, 1), dt.date(2026, 11, 8))
    assert L.MANIFEST == b.manifest and L.PEDIGREE == b.pedigree


def test_next_year_bundle_paths():
    b = Y.staged(2027)
    assert b.table.name == "table-2026" and b.out.name == "v1-2027" and b.manifest.name == "limited-v1-2027.json"
    assert (b.table_end, b.cut_history, b.ukc_window_end) == (dt.date(2026, 12, 31), dt.date(2027, 1, 1), dt.date(2026, 12, 31))


NEXT = max(Y.ACTIVE) + 1  # まだ登録されていない年(年を登録した後もテストが通るよう、2027 と書かない)


def test_only_active_years_are_served():
    assert all(Y.for_year(y) is not None for y in Y.ACTIVE)
    assert Y.for_year(NEXT) is None and Y.for_year(2025) is None


def test_cycle_unregistered_year_stops_but_still_settles(tmp_path, monkeypatch):
    now = dt.datetime(NEXT, 1, 5, 21, 1, tzinfo=RN.JST)
    RN.state(tmp_path, [], RN.record(tmp_path), now - dt.timedelta(minutes=1))
    seen, settled = [], []
    real_state = RN.state
    monkeypatch.setattr(RN, "state", lambda *a, **k: seen.append(real_state(*a, **k)) or seen[-1])
    monkeypatch.setattr(RN, "integrity", lambda: [])
    monkeypatch.setattr(RN, "ukc_gap", lambda d: pytest.fail("no input check without a model"))
    monkeypatch.setattr(RN, "morning", lambda *a, **k: pytest.fail("morning must not run"))
    monkeypatch.setattr(RN, "settle", lambda d, out: settled.append(d) or [])
    old = tmp_path / f"{NEXT - 1}-12-28"
    old.mkdir()
    (old / "decisions.jsonl").write_text("")
    r = RN.cycle(now, tmp_path)
    assert r["integrity"] == [f"NO_MODEL_FOR_YEAR:{NEXT}"] and r["display"] is False
    assert seen and all(s["display"] is False for s in seen)
    assert dt.date(NEXT - 1, 12, 28) in settled  # 前の年の精算は続ける


def test_morning_refuses_unregistered_year(tmp_path):
    with pytest.raises(ValueError, match=f"NO_MODEL_FOR_YEAR:{NEXT}"):
        RN.morning(dt.date(NEXT, 1, 5), tmp_path)


def test_raw_scores_rejects_manifest_of_other_year():
    man = {"predict_year": 2026, "models": {}}
    with pytest.raises(ValueError, match="MANIFEST_YEAR_MISMATCH"):
        L.raw_scores(pd.DataFrame(), man, Y.staged(2027))


# ---------- 血統名と、過去走の流れの列(specs/233) ----------
def test_keep_names_keeps_last_years_names_and_adds_new_horses(tmp_path):
    import table as T
    prev = Y.staged(2027, tmp_path)
    prev.table.mkdir(parents=True)
    cols = ["horse_id", "sire", "dam", "damsire"]
    pd.DataFrame([["a", "旧", "d", None]], columns=cols).to_parquet(prev.pedigree, index=False)
    now = pd.DataFrame([["0", "s0", "d0", "x"], ["a", "新", "d", "y"], ["b", "s", "e", None]], columns=cols)
    got = T.keep_names(now, prev)
    assert got.horse_id.tolist() == ["0", "a", "b"] and got.sire.tolist() == ["s0", "旧", "s"]
    assert got.damsire.isna().tolist() == [False, True, True]
    with pytest.raises(ValueError, match="PEDIGREE_PREV_DIFFERS"):
        T.keep_names(now[now.horse_id != "a"], prev)


@pytest.mark.parametrize("sealed", [False, True])
def test_morning_attaches_flow_only_when_the_manifest_has_it(tmp_path, monkeypatch, sealed):
    class Stop(Exception):
        pass
    seen = {}
    b = Y.staged(Y.FIRST)
    monkeypatch.setattr(RN.L, "manifest", lambda _b: {"predict_year": Y.FIRST, **({"flow": {"k": 1}} if sealed else {})})
    monkeypatch.setattr(RN, "ukc_gap", lambda d: _gap(0))
    monkeypatch.setattr(RN.L, "main_features", lambda d, b=None: pd.DataFrame({"sex": ["牡"]}))

    def attach(f, d, bb, want):
        seen["want"] = want
        return f.assign(r=1.0), {"days": 1}

    def stop(*a, **k):
        raise Stop
    monkeypatch.setattr(RN.FL, "attach", attach)
    monkeypatch.setattr(RN.L, "history_for", stop)
    with pytest.raises(Stop):
        RN.morning(dt.date(Y.FIRST, 12, 26), tmp_path)
    assert b.year == Y.FIRST and seen == ({"want": {"k": 1}} if sealed else {})
