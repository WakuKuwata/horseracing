"""more.py(調教分析の 16 列と、過去走の文章の点数)の単体テスト。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_more.py -q
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import more as MR
import run as RN
import years as Y

DAY = dt.date(2026, 12, 19)
KEY = "06264101"  # 中山 26 年 4 回 1 日目 1R


def _cyb(tmp_path, monkeypatch, *, at=(2026, 12, 18, 16, 30, 0), index=b" 55", name="CYB261219.txt"):
    rec = bytearray(b" " * 94)
    rec[0:8], rec[8:10], rec[29:32], rec[35:36] = KEY.encode(), b"03", index, b"1"
    p = tmp_path / DAY.isoformat() / "jrdb-0800/archives/CYB261219.zip"
    p.parent.mkdir(parents=True)
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(zipfile.ZipInfo(name, date_time=at), bytes(rec) + b"\r\n")
    monkeypatch.setattr(MR.D, "MORNING", tmp_path)
    monkeypatch.setattr(MR, "_archive", lambda k, d: None)


def test_cyb_reads_index_counts_and_blanks(tmp_path, monkeypatch):
    _cyb(tmp_path, monkeypatch)
    t, info = MR.cyb_day(DAY)
    assert info["status"] == "OK" and t.horse_number.tolist() == [3]
    assert t.cyb_workout_index[0] == 55 and t.cyb_course_slope[0] == 0 and np.isnan(t.cyb_finish_index[0])  # 本数の空欄は 0・指数の空欄は空


@pytest.mark.parametrize("at,status", [((2026, 12, 18, 22, 59, 58), "OK"), ((2026, 12, 18, 23, 0, 0), "LATE"), ((2026, 12, 19, 7, 0, 0), "LATE")])
def test_cyb_written_after_23_the_day_before_is_left_blank(tmp_path, monkeypatch, at, status):
    _cyb(tmp_path, monkeypatch, at=at)
    t, info = MR.cyb_day(DAY)
    assert info["status"] == status and (len(t) == 1) == (status == "OK")


def test_cyb_missing_day_gives_blank_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(MR.D, "MORNING", tmp_path)
    monkeypatch.setattr(MR, "_archive", lambda k, d: None)
    t, info = MR.cyb_day(DAY)
    x = MR._join(pd.DataFrame({"race_id": ["r"], "horse_number": [1]}), t)
    assert info == {"status": "NO_FILE"} and list(x) == MR.CYB and x.isna().all().all()


def test_cyb_of_another_day_stops(tmp_path, monkeypatch):
    _cyb(tmp_path, monkeypatch, name="CYB261220.txt")
    with pytest.raises(ValueError, match="CYB_ZIP_NAMES"):
        MR.cyb_day(DAY)


# ---------- 文章 ----------
@pytest.fixture
def text(tmp_path, monkeypatch):
    """4 走前まである馬 a・初出走の馬 b。点数は式を通さず表の値で確かめる。"""
    b = Y.staged(2027, tmp_path)
    o = MR.text_dir(b)
    o.mkdir(parents=True)
    w = np.linspace(-1, 1, 3 * 2**16 + 2**13).astype(np.float32)
    np.save(o / "weights.npy", w)
    pd.DataFrame({"day": pd.to_datetime(["2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01"]), "race_id": list("1234"), "horse_id": "a",
                  "score": [100.0, 1.0, 2.0, 3.0]}).to_parquet(o / "runs.parquet")
    want = {"text": {"intercept": 0.25, "b": 0.5, "probe": MR.score_runs(MR.PROBE, w, 0.25).tolist(),
                     "weights_sha256": MR.sha(o / "weights.npy"), "runs_sha256": MR.sha(o / "runs.parquet")}}
    monkeypatch.setattr(MR, "_text_files", lambda day: ([], {}))
    return b, want, pd.DataFrame({"race_id": ["R", "R", "Q"], "horse_id": ["a", "b", "a"]})


def test_text_uses_the_last_three_runs_and_zero_for_newcomers(text):
    b, want, t = text
    adj, info = MR.text_adj(t, DAY, b, want)
    assert adj.tolist() == [1.0, 0.0, 1.0] and info["covered"] == 2  # 0.5 × (3+2+1)/3


def test_text_ignores_runs_within_a_week(text):
    b, want, t = text
    assert MR.text_adj(t, dt.date(2026, 8, 7), b, want)[0][0] == pytest.approx(0.5 * (100 + 1 + 2) / 3)
    assert MR.text_adj(t, dt.date(2026, 8, 8), b, want)[0][0] == 1.0


def test_text_not_delivered_turns_the_whole_race_off(text, monkeypatch):
    b, want, t = text
    monkeypatch.setattr(MR, "_text_files", lambda day: ([], {dt.date(2026, 12, 12): {"b"}}))
    adj, info = MR.text_adj(t, DAY, b, want)
    assert adj.tolist() == [0.0, 0.0, 1.0] and info["races_without_text"] == 1


def test_text_new_files_are_scored_with_the_sealed_formula(text, monkeypatch):
    b, want, t = text
    f = MR.PROBE.iloc[:1].assign(day=pd.Timestamp("2026-12-05"), race_id="9", horse_id="b")
    monkeypatch.setattr(MR, "_text_files", lambda day: ([f], {}))
    assert MR.text_adj(t, DAY, b, want)[0][1] == 0.5 * want["text"]["probe"][0]


@pytest.mark.parametrize("name,code", [("runs.parquet", "TEXT_FILES_CHANGED"), ("weights.npy", "TEXT_FILES_CHANGED"), (None, "TEXT_PROBE_CHANGED")])
def test_text_stops_when_the_sealed_files_or_the_library_change(text, name, code):
    b, want, t = text
    if name:
        (MR.text_dir(b) / name).write_bytes(b"x")
    else:
        want["text"]["probe"][0] += 1e-6
    with pytest.raises(ValueError, match=code):
        MR.text_adj(t, DAY, b, want)


def test_text_files_reports_the_runners_of_undelivered_days(monkeypatch):
    days = [(dt.date(2026, 12, 5), Path("a")), (dt.date(2026, 12, 6), Path("b"))]
    asked = {}
    monkeypatch.setattr(MR.FL, "files", lambda s, e: asked.update(s=s, e=e) or days)
    monkeypatch.setattr(MR, "_archive", lambda k, d: Path("z") if d.day == 5 else None)
    monkeypatch.setattr(MR, "_member", lambda k, d, z: (b"", None))
    monkeypatch.setattr(MR, "decode_skb", lambda d, body: pd.DataFrame({"horse_id": ["x"]}))
    monkeypatch.setattr(MR, "_sed_horses", lambda d, sed: {"y", None})
    got, missing = MR._text_files(DAY)
    assert len(got) == 1 and missing == {dt.date(2026, 12, 6): {"y"}}
    assert asked == {"s": dt.date(2026, 11, 9), "e": dt.date(2026, 12, 12)}


# ---------- 使う束と、待ち方 ----------
def test_only_bundles_from_2026_use_it():
    assert not MR.on(Y.staged(2025)) and MR.on(Y.staged(2026)) and MR.on(Y.staged(2027))
    assert MR.add(pd.DataFrame({"x": [1]}), {"predict_year": 2026}) == 0.0


def test_add_refuses_a_missing_value():
    with pytest.raises(ValueError, match="TEXT_ADJ_NOT_FINITE"):
        MR.add(pd.DataFrame({MR.ADJ: [np.nan]}), {"more": {}})


def test_morning_waits_for_cyb_until_the_limit(monkeypatch):
    at = lambda h, m: dt.datetime(2027, 1, 5, h, m, tzinfo=RN.JST)  # noqa: E731
    monkeypatch.setattr(MR.Y, "for_year", lambda y: Y.staged(y))
    monkeypatch.setattr(MR, "cyb_file", lambda d: None)
    assert not MR.ready(dt.date(2027, 1, 5), at(8, 0)) and MR.ready(dt.date(2027, 1, 5), at(8, 15))
    assert not MR.ready(DAY, at(8, 0)) and MR.ready(DAY, at(8, 15))  # 2026 年の束も待つ(specs/246)
    assert MR.ready(dt.date(2025, 12, 28), at(8, 0))
    monkeypatch.setattr(MR, "cyb_file", lambda d: Path("x"))
    assert MR.ready(dt.date(2027, 1, 5), at(8, 0))


def test_columns_follow_the_research_order():
    assert MR.CYB[-4:] == ["cyb_workout_index", "cyb_finish_index", "cyb_week_before_index", "cyb_finish_change_code"] and len(MR.CYB) == 16
    assert json.dumps(MR.CYB_FACT) == json.dumps(MR.CYB[:12])
