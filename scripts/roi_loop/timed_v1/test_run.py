"""timed-v1 の実行(run.py)の単体テスト。実データでの通し(12/13 の前日判断・精算)は spec §11 に記録する。

  training/.venv/bin/python -m pytest scripts/roi_loop/timed_v1/test_run.py -q
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("timed_v1_run", Path(__file__).resolve().parent / "run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
JST = R.JST
DAY = dt.date(2026, 12, 19)
CUT = R.cutoff_of(DAY)


def test_cutoff_is_eve_2330():
    assert CUT == dt.datetime(2026, 12, 18, 23, 30, tzinfo=JST)


# ---------- 受領と束 ----------
def _saved(root: Path, sub: str, name: str, body: bytes, at: dt.datetime, *, tamper: bool = False) -> Path:
    """他のジョブの取得回(members/・archives/・entry-manifest.json)を作る。"""
    run = root / sub
    (run / "members").mkdir(parents=True, exist_ok=True)
    (run / "archives").mkdir(parents=True, exist_ok=True)
    p = run / "members" / name
    p.write_bytes(body)
    z = run / "archives" / name.replace(".txt", ".zip")
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(name, body + (b"x" if tamper else b""))
    mf = run / "entry-manifest.json"
    m = json.loads(mf.read_text()) if mf.exists() else {"archives": {}}
    m["archives"][name[:3]] = {"path": str(z), "sha256": hashlib.sha256(z.read_bytes()).hexdigest(),
                               "observed_at": at.astimezone(dt.timezone.utc).isoformat()}
    mf.write_text(json.dumps(m))
    os.utime(p, (0, 0))  # mtime は使わない
    return p


def _fake_parsers(monkeypatch):
    """本文の書式: KYI は「race:馬番,馬番」の行、BAC は「race:頭数」の行、UKC は馬 ID を空白区切り。"""
    def kyi(path, day):
        rows = []
        for line in Path(path).read_text().splitlines():
            rid, nums = line.split(":")
            rows += [{"race_id": rid, "horse_id": f"{rid}-{n}", "horse_number": int(n)} for n in nums.split(",")]
        return pd.DataFrame(rows, columns=["race_id", "horse_id", "horse_number"])
    monkeypatch.setattr(R.D, "read_kyi_day", kyi)
    monkeypatch.setattr(R, "bac_heads", lambda path, day: {x.split(":")[0]: int(x.split(":")[1]) for x in Path(path).read_text().splitlines()})
    monkeypatch.setattr(R.D, "read_ukc_rows", lambda path, day: pd.DataFrame({"horse_id": Path(path).read_text().split()}))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "SAVED", ("a/*/members/{name}",))
    monkeypatch.setattr(R.D, "FORMAL", tmp_path / "formal")
    monkeypatch.setattr(R.D, "ukc_files_after_history", lambda d: [])
    _fake_parsers(monkeypatch)
    return tmp_path


def test_bundle_takes_latest_before_cutoff(env):
    out = env / "out"
    _saved(env, "a/1", "BAC261219.txt", b"r1:3", CUT - dt.timedelta(hours=3))
    _saved(env, "a/1", "KYI261219.txt", b"r1:1,2,3", CUT - dt.timedelta(hours=3))
    _saved(env, "a/2", "KYI261219.txt", b"r1:1,2,3\n", CUT - dt.timedelta(minutes=1))
    _saved(env, "a/3", "KYI261219.txt", b"r1:1,2,3,4", CUT + dt.timedelta(minutes=1))  # 締切の後
    _saved(env, "a/4", "KYI261219.txt", b"r1:1", CUT - dt.timedelta(minutes=30), tamper=True)  # zip と中身が違う
    (env / "a/5/members").mkdir(parents=True)
    (env / "a/5/members/UKC261219.txt").write_bytes(b"r1-1 r1-2 r1-3")  # manifest の無い保存は使わない
    b = R.make_bundle(DAY, out)
    assert (out / DAY.isoformat() / b["files"]["KYI"]["file"]).read_bytes() == b"r1:1,2,3\n"
    assert b["files"]["KYI"]["complete"] and b["files"]["KYI"]["versions_seen"] == 2
    assert b["files"]["UKC"] is None


def test_bundle_prefers_older_complete_kyi(env):
    out = env / "out"
    _saved(env, "a/1", "BAC261219.txt", b"r1:3\nr2:2", CUT - dt.timedelta(hours=3))
    _saved(env, "a/1", "KYI261219.txt", b"r1:1,2,3\nr2:1,2", CUT - dt.timedelta(hours=3))
    _saved(env, "a/2", "KYI261219.txt", b"r1:1,3\nr2:1,2", CUT - dt.timedelta(hours=1))  # 1 頭欠け
    b = R.make_bundle(DAY, out)
    assert b["files"]["KYI"]["source"].startswith("a/1/") and b["files"]["KYI"]["complete"]


def test_bundle_marks_incomplete_races_when_no_complete_version(env):
    out = env / "out"
    _saved(env, "a/1", "BAC261219.txt", b"r1:3\nr2:2\nr3:2", CUT - dt.timedelta(hours=3))
    _saved(env, "a/1", "KYI261219.txt", b"r1:1,3\nr2:1,2", CUT - dt.timedelta(hours=1))
    b = R.make_bundle(DAY, out)
    assert b["files"]["KYI"]["incomplete_races"] == {"r1": "KYI_INCOMPLETE", "r3": "KYI_MISSING_RACE"}


def test_bundle_rejects_swap_after_verification(env, monkeypatch):
    out = env / "out"
    p = _saved(env, "a/1", "BAC261219.txt", b"r1:3", CUT - dt.timedelta(hours=3))
    orig = R.candidates

    def swapped(day, out_):
        c = orig(day, out_)
        p.write_bytes(b"r1:9")  # 照合の後に差し替え
        return c
    monkeypatch.setattr(R, "candidates", swapped)
    assert R.make_bundle(DAY, out)["files"]["BAC"] is None


def test_ukc_prefers_version_covering_all_horses(env):
    out = env / "out"
    _saved(env, "a/1", "BAC261219.txt", b"r1:2", CUT - dt.timedelta(hours=3))
    _saved(env, "a/1", "KYI261219.txt", b"r1:1,2", CUT - dt.timedelta(hours=3))
    _saved(env, "a/1", "UKC261219.txt", b"r1-1 r1-2", CUT - dt.timedelta(hours=3))
    _saved(env, "a/2", "UKC261219.txt", b"r1-1", CUT - dt.timedelta(hours=1))
    b = R.make_bundle(DAY, out)
    assert b["files"]["UKC"]["source"].startswith("a/1/") and b["files"]["UKC"]["missing_horses"] == 0


def test_fetched_copy_needs_matching_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "SAVED", ())
    out = tmp_path / "out"
    d = out / DAY.isoformat() / "fetch"
    d.mkdir(parents=True)
    (d / "UKC261219.txt").write_bytes(b"ukc")
    row = {"kind": "UKC", "at": "2026-12-18T19:00:00+09:00", "ok": True, "received_at": "2026-12-18T19:00:05+09:00",
           "sha256": "0" * 64}
    (out / DAY.isoformat() / "fetch.jsonl").write_text(json.dumps(row) + "\n")
    assert R.candidates(DAY, out)["UKC"] == []


def test_incomplete_races():
    kyi = pd.DataFrame({"race_id": ["a", "a", "b", "b", "b"], "horse_number": [1, 2, 1, 2, 4]})
    assert R.incomplete_races(kyi, {"a": 2, "b": 3, "c": 5}) == {"b": "KYI_INCOMPLETE", "c": "KYI_MISSING_RACE"}
    assert R.incomplete_races(kyi, {"a": 2}) == {"b": "BAC_MISSING_RACE"}


# ---------- アダプター ----------
def test_sed_day_is_seven_days_before():
    assert R.sed_day(DAY) == dt.date(2026, 12, 12)


def test_fetch_due_adds_sed_only_when_needed(tmp_path):
    eve = dt.datetime(2026, 12, 18, 19, 0, tzinfo=JST)
    assert R.fetch_due(DAY, eve, tmp_path, sed_needed=True) == ["KYI", "BAC", "UKC", "SED"]
    assert "SED" not in R.fetch_due(DAY, eve, tmp_path, sed_needed=False)


# ---------- 過去走の SED(確定版の証跡・自前の取得)----------
SED_DAY = dt.date(2026, 12, 12)  # 土曜。確定版は 12/17(木)16:00 から
FORMAL_AT = dt.datetime(2026, 12, 18, 19, 5, tzinfo=JST)


def _sed_bytes(details: bool = True, n: int = 3) -> bytes:
    from horseracing_scrape.jrdb.layout import sed as SL
    fields = [f for f in SL.LAYOUT.fields if f.name in ("first_3f", "last_3f")]
    out = b""
    for i in range(n):
        rec = bytearray(b"0" * (SL.LAYOUT.record_length - 2))
        for f in fields:
            rec[f.start - 1:f.start - 1 + f.length] = (b"345" if details else b"000")
        out += bytes(rec) + b"\r\n"
    return out


def _formal(root: Path, day: dt.date, body: bytes, *, fetched: dt.datetime, processed: dt.datetime, tamper: bool = False) -> Path:
    from scripts.jrdb_morning184.common import seal
    d = root / day.isoformat()
    att = d / "attempts" / "1"
    att.mkdir(parents=True)
    mem = att / f"SED{day:%y%m%d}.txt"
    mem.write_bytes(body)
    arc = att / "archive.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr(mem.name, body + (b"x" if tamper else b""))
    doc = {"archive_name": f"SED{day:%y%m%d}.zip", "archive_path": str(arc), "archive_sha": R.sha(arc), "data_date": day.isoformat(),
           "fetched_at": fetched.isoformat(), "kind": "SED", "member_path": str(mem), "member_sha": R.sha(mem),
           "processed_at": processed.isoformat(), "requested_at": fetched.isoformat(), "source": "jrdb",
           "status": "CAPTURED_FORMAL_NATIVE_SED"}
    (d / "source.json").write_text(json.dumps(seal(doc, "receipt_sha")))
    os.utime(mem, (0, 0))  # mtime は使わない
    return mem


@pytest.fixture
def formal(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R.D, "FORMAL", tmp_path / "formal")
    return tmp_path / "formal"


def test_formal_details_helper():
    assert R.formal_details(_sed_bytes(True)) and not R.formal_details(_sed_bytes(False))


def test_formal_receipt_uses_processed_at_not_mtime(formal):
    _formal(formal, SED_DAY, _sed_bytes(), fetched=FORMAL_AT, processed=FORMAL_AT + dt.timedelta(seconds=1))
    assert R.formal_receipt(SED_DAY, CUT)["via"] == "formal"
    assert R.formal_receipt(SED_DAY, FORMAL_AT) is None  # 締切の後に処理(mtime は古くても使わない)


@pytest.mark.parametrize(("kw", "body", "err"), [
    ({"tamper": True}, True, "FORMAL_MEMBER_CHANGED"),
    ({}, False, "FORMAL_DETAILS_MISSING"),
    ({"fetched": dt.datetime(2026, 12, 13, 9, 0, tzinfo=JST)}, True, "FORMAL_RECEIPT_INVALID"),  # 速報の時刻
])
def test_formal_receipt_rejects(formal, kw, body, err):
    at = kw.pop("fetched", FORMAL_AT)
    _formal(formal, SED_DAY, _sed_bytes(body), fetched=at, processed=at + dt.timedelta(seconds=1), **kw)
    with pytest.raises(ValueError, match=err):
        R.formal_receipt(SED_DAY, CUT)


def test_formal_receipt_detects_member_swap(formal):
    m = _formal(formal, SED_DAY, _sed_bytes(), fetched=FORMAL_AT, processed=FORMAL_AT)
    m.write_bytes(_sed_bytes(n=4))
    with pytest.raises(ValueError, match="FORMAL_BYTES_CHANGED"):
        R.formal_receipt(SED_DAY, CUT)


def _fetched(out: Path, body: bytes, fetched: dt.datetime, received: dt.datetime):
    f = out / DAY.isoformat() / "fetch"
    f.mkdir(parents=True, exist_ok=True)
    (f / "SED261212.txt").write_bytes(body)
    R._append(out / DAY.isoformat() / "fetch.jsonl", {"kind": "SED", "data_date": "2026-12-12", "ok": True, "at": "x",
                                                      "sha256": hashlib.sha256(body).hexdigest(), "fetched_at": fetched.isoformat(),
                                                      "received_at": received.isoformat()})


def test_fetched_sed_must_be_formal_and_before_cutoff(formal):
    out, broot = formal.parent / "out", formal.parent / "out" / DAY.isoformat() / "bundle"
    broot.mkdir(parents=True)
    _fetched(out, _sed_bytes(), FORMAL_AT, CUT + dt.timedelta(minutes=1))  # 締切の後
    assert R.fetched_sed(DAY, out, CUT, broot) is None
    _fetched(out, _sed_bytes(False), FORMAL_AT, FORMAL_AT)  # 確定版の項目が無い
    assert R.fetched_sed(DAY, out, CUT, broot) is None
    _fetched(out, _sed_bytes(), FORMAL_AT, FORMAL_AT)
    got = R.fetched_sed(DAY, out, CUT, broot)
    assert got["via"] == "fetch" and (formal.parent / got["path"]).read_bytes() == _sed_bytes()


def test_history_inputs_prefers_formal_then_fetch(formal, monkeypatch):
    monkeypatch.setattr(R.D, "ukc_files_after_history", lambda d: [])
    out = formal.parent / "out"
    broot = out / DAY.isoformat() / "bundle"
    broot.mkdir(parents=True)
    _formal(formal, dt.date(2026, 12, 6), _sed_bytes(), fetched=dt.datetime(2026, 12, 12, 7, 0, tzinfo=JST),
            processed=dt.datetime(2026, 12, 12, 7, 0, tzinfo=JST))
    _fetched(out, _sed_bytes(), FORMAL_AT, FORMAL_AT)
    h = R.history_inputs(DAY, out, CUT, broot)
    assert [(x["date"], x["via"]) for x in h["sed"]] == [("2026-12-06", "formal"), ("2026-12-12", "fetch")]
    assert h["problems"] == []


def _hist_env(monkeypatch, sed_days: dict, bacs=None):
    monkeypatch.setattr(R.D, "HISTORY_END", dt.date(2026, 12, 1))
    monkeypatch.setattr(R, "formal_days", lambda: set())
    monkeypatch.setattr(R, "saved_bac_days", lambda a, b: bacs or {})
    monkeypatch.setattr(R.D, "read_sed_facts", lambda files: sed_days[files[0][0]])
    return {"sed": [{"date": d.isoformat(), "path": "x"} for d in sed_days], "problems": []}


def _sed_frame(race, nums):
    return pd.DataFrame({"race_id": race, "horse_number": nums})


def _db(rows):
    return pd.DataFrame(rows, columns=["race_date", "race_id", "horse_number", "entry_status"])


def test_history_check_ok_and_horse_missing(monkeypatch):
    d = dt.date(2026, 12, 6)
    h = _hist_env(monkeypatch, {d: _sed_frame(["r"] * 2, [1, 2])})
    db = _db([(d, "r", 1, "started"), (d, "r", 2, "started"), (d, "r", 3, "cancelled")])
    assert R.history_check(DAY, h, db)[0] == []
    db = _db([(d, "r", 1, "started"), (d, "r", 2, "started"), (d, "r", 3, "started")])
    assert R.history_check(DAY, h, db)[0] == ["HISTORY_SED_INCOMPLETE:2026-12-06:1/3"]


def test_history_check_db_missing_and_sed_missing(monkeypatch):
    d6, d12 = dt.date(2026, 12, 6), dt.date(2026, 12, 12)
    h = _hist_env(monkeypatch, {d12: _sed_frame(["q"], [1])})
    db = _db([(d6, "r", 1, "started")])  # 12/12 は SED があるのに DB に行が無い・12/06 は SED が無い(8 日以上前の欠け)
    assert R.history_check(DAY, h, db)[0] == ["HISTORY_SED_MISSING:2026-12-06", "HISTORY_DB_MISSING:2026-12-12"]


def test_history_check_bac_day_without_anything(monkeypatch):
    d = dt.date(2026, 12, 5)
    h = _hist_env(monkeypatch, {}, bacs={d: Path("BAC261205.txt")})  # DB は 0 件でも、BAC があれば開催日
    assert R.history_check(DAY, h, _db([]))[0] == ["HISTORY_SED_MISSING:2026-12-05"]


def test_history_check_fails_closed_without_db(monkeypatch):
    h = _hist_env(monkeypatch, {})
    monkeypatch.setattr(R, "db_history", lambda a, b: (_ for _ in ()).throw(OSError("down")))
    assert R.history_check(DAY, h)[0] == ["HISTORY_CHECK_FAILED:OSError"]


def test_adapter_returns_only_frozen_lists(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    root = tmp_path / DAY.isoformat()
    (root / "bundle").mkdir(parents=True)
    for k in ("KYI", "UKC", "BAC"):
        (root / "bundle" / f"{k}261219.txt").write_bytes(k.encode())
    (tmp_path / "s.txt").write_text("s")
    (tmp_path / "u.txt").write_text("u")
    b = {"files": {k: {"file": f"bundle/{k}261219.txt", "sha256": R.sha(root / "bundle" / f"{k}261219.txt")} for k in ("KYI", "UKC", "BAC")},
         "history": {"sed": [{"date": "2026-12-12", "path": "s.txt", "sha256": R.sha(tmp_path / "s.txt")}],
                     "ukc": [{"date": "2026-12-13", "path": "u.txt", "sha256": R.sha(tmp_path / "u.txt")}]}}
    orig = (R.D.day_file, R.D.ukc_files_after_history, R.D.formal_sed_after_history)
    with R.adapter(DAY, b, root):
        assert R.D.day_file("KYI", DAY) == root / "bundle" / "KYI261219.txt"
        assert R.D.formal_sed_after_history(dt.date(2026, 12, 12)) == [(dt.date(2026, 12, 12), tmp_path / "s.txt")]
        assert R.D.ukc_files_after_history(DAY) == [(dt.date(2026, 12, 13), tmp_path / "u.txt"), (DAY, root / "bundle" / "UKC261219.txt")]
        for call in (lambda: R.D.formal_sed_after_history(dt.date(2026, 12, 18)), lambda: R.D.day_file("KYI", dt.date(2026, 12, 18)),
                     lambda: R.D.ukc_files_after_history(dt.date(2026, 12, 18))):
            with pytest.raises(ValueError, match="UNEXPECTED"):
                call()
    assert (R.D.day_file, R.D.ukc_files_after_history, R.D.formal_sed_after_history) == orig
    (tmp_path / "s.txt").write_text("changed")
    with pytest.raises(ValueError, match="BUNDLE_CHANGED"):
        with R.adapter(DAY, b, root):
            pass


def test_sed_audit_records_once_and_keeps_decision(formal, monkeypatch):
    out = formal.parent / "out"
    root = out / DAY.isoformat()
    root.mkdir(parents=True)
    (formal.parent / "mine.txt").write_bytes(_sed_bytes())
    meta = {"status": "PUBLISHED", "bundle": {"history": {"sed": [{"date": "2026-12-12", "path": "mine.txt", "via": "fetch",
                                                                    "sha256": R.sha(formal.parent / "mine.txt")}]}}}
    R._write_atomic(root / "day.json", meta)
    R._write_lines_atomic(root / "decisions.jsonl", [{"decision_id": "a"}])
    before = R.sha(root / "decisions.jsonl")
    assert R.sed_audit(DAY, CUT + dt.timedelta(hours=1), out) is None  # 確定版がまだ無い
    _formal(formal, SED_DAY, _sed_bytes(n=4), fetched=FORMAL_AT, processed=DAY_MORNING)
    frames = {"mine.txt": pd.DataFrame({"race_id": ["r"] * 3, "horse_id": ["a", "b", "c"], "x": [1.0, 2.0, np.nan]}),
              "formal": pd.DataFrame({"race_id": ["r"] * 4, "horse_id": ["a", "b", "c", "d"], "x": [1.0, 9.0, np.nan, 1.0]})}
    monkeypatch.setattr(R.D, "read_sed_facts", lambda files: frames["mine.txt" if files[0][1].name == "mine.txt" else "formal"])
    a = R.sed_audit(DAY, DAY_MORNING + dt.timedelta(minutes=5), out)
    assert not a["same_bytes"] and a["rows_only_formal"] == 1 and a["columns_differ"] == {"x": 1}
    assert R.sed_audit(DAY, DAY_MORNING + dt.timedelta(minutes=10), out) is None  # 一度だけ
    assert R.sha(root / "decisions.jsonl") == before


DAY_MORNING = dt.datetime(2026, 12, 19, 7, 33, tzinfo=JST)


# ---------- 判断の段取り ----------
def test_decide_guards(tmp_path):
    with pytest.raises(ValueError, match="OUTSIDE_DECIDE_WINDOW"):
        R.decide_day(DAY, CUT - dt.timedelta(minutes=1), tmp_path)
    with pytest.raises(ValueError, match="OUTSIDE_DECIDE_WINDOW"):
        R.decide_day(DAY, CUT + dt.timedelta(minutes=30), tmp_path)
    (tmp_path / DAY.isoformat()).mkdir()
    (tmp_path / DAY.isoformat() / "decisions.jsonl").write_text("")
    with pytest.raises(ValueError, match="DECISIONS_EXIST_USE_RECOVER"):
        R.decide_day(DAY, CUT + dt.timedelta(minutes=1), tmp_path)
    (tmp_path / DAY.isoformat() / "day.json").write_text("{}")
    with pytest.raises(ValueError, match="ALREADY_DECIDED"):
        R.decide_day(DAY, CUT + dt.timedelta(minutes=1), tmp_path)


def test_decide_refuses_on_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "integrity", lambda *a: ["SHA:scripts/roi_loop/forward/daily.py"])
    with pytest.raises(ValueError, match="INTEGRITY"):
        R.decide_day(DAY, CUT + dt.timedelta(minutes=1), tmp_path)
    assert not (tmp_path / DAY.isoformat()).exists()


def test_no_model_for_other_years():
    assert R.model_year(dt.date(2027, 1, 5)) == ["NO_MODEL_FOR_YEAR:2027"]


def _rowset(day=DAY):
    return [{"race_id": "r1", "date": day.isoformat(), "version": "timed-v1", "decision_id": "a", "status": "OK", "pick": 3,
             "post_at": "2026-12-19T10:00+09:00"},
            {"race_id": "r2", "date": day.isoformat(), "version": "timed-v1", "decision_id": "b", "status": "UNAVAILABLE",
             "reasons": ["O_MISSING"]}]


def test_recover_publishes_without_recomputing(tmp_path, monkeypatch):
    root = tmp_path / DAY.isoformat()
    R._write_lines_atomic(root / "decisions.jsonl", _rowset())
    R._write_atomic(root / "pending.json", {"date": DAY.isoformat(), "version": "timed-v1", "cutoff": CUT.isoformat()})
    monkeypatch.setattr(R, "decide_day", lambda *a, **k: pytest.fail("計算し直してはいけない"))
    t = CUT + dt.timedelta(minutes=40)
    R._day_step(DAY, t, tmp_path, {})
    meta = json.loads((root / "day.json").read_text())
    assert meta["status"] == "PUBLISHED" and meta["races"] == 2 and meta["picks"] == 1 and "recovered_at" in meta
    assert [r["decision_id"] for r in R._rows(root / "published.jsonl")] == ["a", "b"]
    R._day_step(DAY, t + dt.timedelta(minutes=5), tmp_path, {})  # 2 回目は何もしない
    assert len(R._rows(root / "published.jsonl")) == 2


def test_missed_window_is_recorded_not_decided(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "candidates", lambda day, out: {"KYI": [1], "BAC": [], "UKC": []})
    monkeypatch.setattr(R, "decide_day", lambda *a, **k: pytest.fail("遅れて判断してはいけない"))
    R._day_step(DAY, CUT + dt.timedelta(minutes=35), tmp_path, {})
    meta = json.loads((tmp_path / DAY.isoformat() / "day.json").read_text())
    assert meta["status"] == "UNAVAILABLE" and meta["reasons"] == ["MISSED_DECIDE_WINDOW"]


def test_fetch_only_on_expected_race_days(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "candidates", lambda day, out: {"KYI": [], "BAC": [], "UKC": []})
    monkeypatch.setattr(R, "config", lambda: {"fetch": True})
    monkeypatch.setattr(R, "sed_needed", lambda day, now: False)
    sent = []
    monkeypatch.setattr(R, "fetch", lambda day, due, now, out: sent.append((day, due)))
    wed = dt.date(2026, 12, 16)
    monkeypatch.setattr(R.ST, "DSN", "postgresql://invalid.invalid:1/x?connect_timeout=1")
    R._day_step(wed, dt.datetime(2026, 12, 15, 19, 5, tzinfo=JST), tmp_path, {})
    assert sent == []  # 平日で手がかりが無い
    R._day_step(DAY, dt.datetime(2026, 12, 18, 19, 5, tzinfo=JST), tmp_path, {})
    assert sent == [(DAY, ["KYI", "BAC", "UKC"])]  # 土曜


def test_no_inputs_means_no_race_day(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "candidates", lambda day, out: {"KYI": [], "BAC": [], "UKC": []})
    R._day_step(DAY, CUT + dt.timedelta(minutes=5), tmp_path, {})
    assert not (tmp_path / DAY.isoformat() / "day.json").exists()


def test_rows_drops_only_a_torn_last_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2')
    assert R._rows(p) == [{"a": 1}]
    p.write_text('{"a": 1\n{"a": 2}\n')
    with pytest.raises(ValueError):
        R._rows(p)


# ---------- 取得 ----------
def test_fetch_due_window_and_interval(tmp_path):
    eve = dt.datetime(2026, 12, 18, 19, 0, tzinfo=JST)
    assert R.fetch_due(DAY, eve - dt.timedelta(minutes=1), tmp_path) == []
    assert R.fetch_due(DAY, eve, tmp_path) == ["KYI", "BAC", "UKC"]
    assert R.fetch_due(DAY, dt.datetime(2026, 12, 18, 23, 26, tzinfo=JST), tmp_path) == []
    R._append(tmp_path / DAY.isoformat() / "fetch.jsonl", {"kind": "KYI", "at": eve.isoformat(), "ok": True})
    R._append(tmp_path / DAY.isoformat() / "fetch.jsonl", {"kind": "BAC", "at": eve.isoformat(), "ok": False})
    assert R.fetch_due(DAY, eve + dt.timedelta(minutes=10), tmp_path) == ["UKC"]
    assert R.fetch_due(DAY, eve + dt.timedelta(minutes=20), tmp_path) == ["BAC", "UKC"]


def test_fetch_runs_in_live_env(tmp_path, monkeypatch):
    import subprocess
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd))
    R.fetch(DAY, ["KYI", "UKC"], dt.datetime(2026, 12, 18, 19, 0, tzinfo=JST), tmp_path)
    assert calls[0][0].endswith("live/.venv/bin/python") and calls[0][1].endswith("jrdb_get.py")
    assert calls[0][2:4] == ["2026-12-19", "KYI:2026-12-19,UKC:2026-12-19"]
    R.fetch(DAY, ["SED"], dt.datetime(2026, 12, 18, 19, 0, tzinfo=JST), tmp_path)
    assert calls[1][3] == "SED:2026-12-12"


# ---------- 整合・理由・記録 ----------
def test_integrity_detects_change_and_new_modules(tmp_path, monkeypatch):
    f = R.ROOT / "artifacts" / "roi_loop" / "timed-v1" / "trial-test-x.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("a")
    try:
        lock = tmp_path / "lock.json"
        rel = str(f.relative_to(R.ROOT))
        lock.write_text(json.dumps({"files": {rel: R.sha(f)}, "sex_codes": R.SEX_CODES, "modules": R.loaded_code()}))
        assert R.integrity(lock) == []
        f.write_text("b")
        assert R.integrity(lock) == [f"SHA:{rel}"]
        f.write_text("a")
        monkeypatch.setattr(R, "loaded_code", lambda: ["scripts/new_dep.py"])
        assert R.integrity(lock)[0].startswith("LOCK_MODULES_CHANGED")
        assert R.integrity(tmp_path / "none.json") == ["LOCK_MISSING"]
    finally:
        f.unlink()


def test_lock_covers_feature_code():
    mods = R.loaded_code()
    for m in ("scripts/roi_loop/forward/daily.py", "scripts/roi_loop/limited/live.py", "scripts/roi_loop/timed_v1/run.py",
              "scripts/roi_loop/timed_v1/replay.py", "scripts/roi_loop/timed_v1/freeze.py", "scripts/roi_loop/timed_v1/jrdb_get.py",
              "scripts/roi_loop/forward/settle.py"):
        assert m in mods
    assert any(m.startswith("scripts/jrdb_loop_probe197/") for m in mods)


def test_race_reasons():
    feats = pd.DataFrame({"race_id": ["r1"] * 5 + ["r2"] * 4, "horse_id": [f"h{i}" for i in range(9)],
                          "horse_number": [1, 2, 3, 4, 5, 1, 2, 3, 4], "k_kijun_odds": [2, 3, 4, 5, 0, 2, 3, 4, 5],
                          "sex": ["牡"] * 8 + [None]})
    x = feats.set_index(["race_id", "horse_id"])[["k_kijun_odds"]].assign(sex=0, a=[0.0] * 8 + [np.inf])
    f = pd.DataFrame({"f1": [0.0] * 9}, index=x.index)
    bac = pd.DataFrame({"race_id": ["r1", "r2"], "post_min": [600.0, np.nan]})
    why = R.race_reasons(feats, x, f, bac)
    assert why["r1"] == ["O_MISSING"]
    assert set(why["r2"]) == {"UKC_MISSING", "FEATURE_INF", "FIELD_UNDER_5", "POST_UNKNOWN"}


def test_record_counts_only_published_and_skips_refunds(tmp_path):
    d = tmp_path / DAY.isoformat()
    rows = [{"race_id": f"r{i}", "decision_id": k, "status": "OK", "pick": 3} for i, k in enumerate("abcd")]
    R._write_lines_atomic(d / "decisions.jsonl", rows)
    R._write_lines_atomic(d / "published.jsonl", [{"decision_id": k, "published_at": "x", "published_before_post": True} for k in "abc"])
    R._write_lines_atomic(d / "settle.jsonl", [{"decision_id": "a", "refund": False, "return": 350.0},
                                               {"decision_id": "b", "refund": True, "return": 0.0}])
    rec = R.record(tmp_path, since=DAY)
    assert (rec["bets"], rec["hits"], rec["refunds"], rec["pending"], rec["return"]) == (1, 1, 1, 1, 350.0)
