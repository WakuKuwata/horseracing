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
RULE26 = {"thr": 0.9, "cap": 20, "payout_adjust": True, "per_race": "top1"}
VECTORS = R.ROOT / "api" / "tests" / "unit" / "timed_rule_vectors.json"


@pytest.fixture(autouse=True)
def _lock26(tmp_path_factory, monkeypatch):
    """既定の lock(2026 年だけ登録)。本物の lock.json は読まない。"""
    p = tmp_path_factory.mktemp("lock") / "lock.json"
    p.write_text(json.dumps({"years": {"2026": {"manifest_sha256": "a" * 64, "rule": RULE26}}, "files": {}, "modules": [],
                             "sex_codes": R.SEX_CODES}))
    monkeypatch.setattr(R, "LOCK", p)
    return p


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
    monkeypatch.setattr(R, "integrity_of", lambda *a: (["SHA:scripts/roi_loop/forward/daily.py"], "s"))
    with pytest.raises(ValueError, match="INTEGRITY"):
        R.decide_day(DAY, CUT + dt.timedelta(minutes=1), tmp_path)
    assert not (tmp_path / DAY.isoformat()).exists()


def test_no_model_for_other_years(_lock26):
    assert R.model_year(dt.date(2027, 1, 5)) == ["NO_MODEL_FOR_YEAR:2027"]
    assert R.model_year(dt.date(2026, 12, 26)) == []
    doc = json.loads(_lock26.read_text())
    doc["years"]["2027"] = {"manifest_sha256": "b" * 64, "rule": None}
    _lock26.write_text(json.dumps(doc))
    assert R.model_year(dt.date(2027, 1, 5)) == []
    _lock26.write_text("{")  # 壊れた lock は登録なし扱い(整合でも止まる)
    assert R.model_year(dt.date(2026, 12, 26)) == ["NO_MODEL_FOR_YEAR:2026"]


# ---------- 年の登録・規則・年ごとの判断(2027 年の年替わり) ----------
def test_rule_ok_exact_types():
    assert len(R.RULES) == 36 and all(R.rule_ok(r) for r in R.RULES) and R.rule_ok(None)
    assert R.RULES[6] == RULE26
    for bad in ({**RULE26, "cap": 20.0}, {**RULE26, "thr": 1}, {**RULE26, "payout_adjust": 1}, {**RULE26, "per_race": "top2"},
                {**RULE26, "thr": 0.8}, {k: v for k, v in RULE26.items() if k != "cap"}, {**RULE26, "x": 1}, [], "top1"):
        assert not R.rule_ok(bad), bad


def test_lock_years_validation():
    ok = {"years": {"2026": {"manifest_sha256": "a" * 64, "rule": RULE26}, "2027": {"manifest_sha256": "b" * 64, "rule": None}}}
    assert set(R.lock_years(ok)) == {2026, 2027}
    for bad in ({}, {"years": []}, {"years": {"2026": {"manifest_sha256": "a" * 63, "rule": RULE26}}},
                {"years": {"2026": {"manifest_sha256": "a" * 64}}}, {"years": {"2026": {"manifest_sha256": "a" * 64, "rule": {**RULE26, "cap": 20.0}}}},
                {"years": {"02026": {"manifest_sha256": "a" * 64, "rule": RULE26}}}, None):
        assert R.lock_years(bad) == {}, bad


def _rule_cases() -> list[dict]:
    """規則の照合用の固定のベクトル: 同点・O が上限ちょうど・期待値が閾値付近・r̂ の切り捨ての両端・候補なし。"""
    rng = np.random.RandomState(211)
    cases = []
    for k in range(40):
        n = int(rng.randint(5, 10))
        p = rng.dirichlet(np.ones(n))
        O = np.round(rng.choice([1.5, 2.8, 4.0, 7.5, 10.0, 12.0, 20.0, 25.0, 60.0], n) * rng.choice([1.0, 1.0, 0.97, 1.03], n), 1)
        r = rng.choice([0.2, 0.6, 0.95, 1.0, 1.2, 2.5, 5.0], n)
        if k % 4 == 0:  # 同点: 2 頭を同じ値に
            p[1], O[1], r[1] = p[3], O[3], r[3]
        if k % 5 == 0:
            O[0] = 20.0 if k % 10 == 0 else 10.0
        if k % 7 == 0:  # 候補なし
            p = p * 0.01
        cases.append({"race_id": f"r{k:02d}", "horses": list(range(1, n + 1)), "O": [float(x) for x in O],
                      "p": [float(x) for x in p], "r": [float(x) for x in r]})
    return cases


def rule_vectors() -> dict:
    """36 候補それぞれで、r6.bet_mask(研究の選び方)が選ぶ馬番。API の選び直しとの照合に使う(JSON に保存)。"""
    cases = _rule_cases()
    rows = pd.DataFrame([{"race_id": c["race_id"], "horse_number": h, "O": o, "p": p, "r": r}
                         for c in cases for h, o, p, r in zip(c["horses"], c["O"], c["p"], c["r"])])
    picks = {}
    for i, (t, c, a, u) in enumerate(R.r6.CANDS):
        m = R.r6.bet_mask(rows, (t, c, a, u))
        picks[str(i)] = {rid: [int(h) for h in g.horse_number] for rid, g in rows[m].groupby("race_id")}
    return {"rules": R.RULES, "cases": cases, "picks": picks}


def test_rule_vectors_match_bet_mask():
    """保存したベクトル(API のテストが読む)が、今の r6.bet_mask と同じであること。"""
    want = json.loads(VECTORS.read_text())
    got = json.loads(json.dumps(rule_vectors()))
    assert got == want
    assert any(len(v) > 1 for p in want["picks"].values() for v in p.values())  # 複数頭の例がある


def test_ev_used_matches_bet_mask_formula():
    p, O, r = 0.123456789, 7.7, 1.2345
    assert R.ev_used(p, O, r, RULE26) == p * O * r
    assert R.ev_used(p, O, r, {**RULE26, "payout_adjust": False}) == p * O == p * O * 1.0


def test_row_picks_reads_old_and_new_rows():
    assert R.row_picks({"pick": 3}) == [3] and R.row_picks({"pick": None}) == [] and R.row_picks({}) == []
    assert R.row_picks({"pick": None, "picks": [2, 5]}) == [2, 5]


def _results(horses: dict[int, str], pay: dict[int, float], rid="r1"):
    return (pd.DataFrame({"race_id": rid, "horse_number": list(horses), "entry_status": list(horses.values())}),
            pd.DataFrame({"race_id": rid, "horse_number": list(pay), "payout_yen": list(pay.values())}))


def _published(d: Path, rows: list[dict]):
    R._write_lines_atomic(d / "decisions.jsonl", rows)
    R._write_lines_atomic(d / "published.jsonl", [{"decision_id": r["decision_id"], "published_at": "2026-12-18T23:31:00+09:00",
                                                    "published_before_post": True} for r in rows])


def test_settle_multi_pick_per_horse(tmp_path, monkeypatch):
    d = tmp_path / DAY.isoformat()
    _published(d, [{"race_id": "r1", "decision_id": "a", "status": "OK", "pick": None, "picks": [2, 5, 7]}])
    # 7 番は DB に行が無い → 未精算のまま。5 番は取消 → 返還。2 番は的中
    monkeypatch.setattr(R.ST, "results", lambda day: _results({1: "started", 2: "started", 5: "cancelled"}, {2: 450.0}))
    new = R.settle(DAY, tmp_path)
    assert sorted((s["horse"], s["refund"], s["return"]) for s in new) == [(2, False, 450.0), (5, True, 0.0)]
    assert R.settle(DAY, tmp_path) == []  # 再実行で増えない
    monkeypatch.setattr(R.ST, "results", lambda day: _results({1: "started", 2: "started", 5: "cancelled", 7: "started"}, {2: 450.0}))
    new = R.settle(DAY, tmp_path)
    assert [(s["horse"], s["return"]) for s in new] == [(7, 0.0)]
    rec = R.record(tmp_path, since=DAY)
    assert (rec["bets"], rec["hits"], rec["refunds"], rec["pending"], rec["return"]) == (2, 1, 1, 0, 450.0)


def test_settle_dead_heat_pays_each_horse(tmp_path, monkeypatch):
    d = tmp_path / DAY.isoformat()
    _published(d, [{"race_id": "r1", "decision_id": "a", "status": "OK", "pick": None, "picks": [2, 3]}])
    monkeypatch.setattr(R.ST, "results", lambda day: _results({2: "started", 3: "started"}, {2: 310.0, 3: 290.0}))
    assert sorted((s["horse"], s["return"]) for s in R.settle(DAY, tmp_path)) == [(2, 310.0), (3, 290.0)]


def test_settle_old_rows_unchanged(tmp_path, monkeypatch):
    """パッチ前の行(pick だけ)・パッチ前の精算の行は、今までと同じに扱う(二重に精算しない)。"""
    d = tmp_path / DAY.isoformat()
    _published(d, [{"race_id": "r1", "decision_id": "a", "status": "OK", "pick": 3},
                   {"race_id": "r2", "decision_id": "b", "status": "OK", "pick": 4}])
    R._write_lines_atomic(d / "settle.jsonl", [{"race_id": "r1", "date": DAY.isoformat(), "decision_id": "a", "horse": 3,
                                                "refund": False, "return": 520.0, "counted": True, "at": "x"}])
    monkeypatch.setattr(R.ST, "results", lambda day: _results({4: "started"}, {1: 200.0}, rid="r2"))
    new = R.settle(DAY, tmp_path)
    assert [(s["decision_id"], s["horse"], s["return"]) for s in new] == [("b", 4, 0.0)]
    assert set(new[0]) == {"race_id", "date", "decision_id", "horse", "refund", "return", "counted", "at"}


def _fake_parts(rule, year=2026):
    return {"year": year, "rule": rule, "manifest_sha256": "a" * 64, "man": {}, "feats": [], "models": {}}


def test_decide_no_bet_year_writes_day_only(tmp_path, monkeypatch, _lock26):
    doc = json.loads(_lock26.read_text())
    doc["years"]["2027"] = {"manifest_sha256": "b" * 64, "rule": None}
    _lock26.write_text(json.dumps(doc))
    lsha = R.read_lock()[1]
    monkeypatch.setattr(R, "integrity_of", lambda *a: ([], lsha))
    seen = {}
    monkeypatch.setattr(R, "parts", lambda y, ent=None: seen.setdefault("ent", ent) and _fake_parts(None, y))
    monkeypatch.setattr(R, "golden", lambda P, lock=None: seen.setdefault("golden", P["year"]))
    monkeypatch.setattr(R, "make_bundle", lambda *a: pytest.fail("買わない年は束を作らない"))
    day = dt.date(2027, 1, 5)
    meta = R.decide_day(day, R.cutoff_of(day) + dt.timedelta(minutes=1), tmp_path)
    assert meta["status"] == "NO_BET_YEAR" and meta["rule"] is None and meta["predict_year"] == 2027
    assert meta["lock_sha256"] == lsha and seen == {"ent": doc["years"]["2027"], "golden": 2027}
    assert not (tmp_path / day.isoformat() / "decisions.jsonl").exists()
    assert json.loads((tmp_path / day.isoformat() / "day.json").read_text())["status"] == "NO_BET_YEAR"


def test_decide_refuses_unregistered_year_and_lock_swap(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "integrity_of", lambda *a: ([], R.read_lock()[1]))
    day = dt.date(2027, 1, 5)
    with pytest.raises(ValueError, match="NO_MODEL_FOR_YEAR:2027"):
        R.decide_day(day, R.cutoff_of(day) + dt.timedelta(minutes=1), tmp_path)
    monkeypatch.setattr(R, "integrity_of", lambda *a: ([], "0" * 64))  # 照合した後に lock が差し替えられた
    with pytest.raises(ValueError, match="LOCK_CHANGED"):
        R.decide_day(DAY, CUT + dt.timedelta(minutes=1), tmp_path)
    assert not (tmp_path / day.isoformat()).exists() and not (tmp_path / DAY.isoformat()).exists()


def test_state_carries_lock_generation(tmp_path):
    st = R.state(tmp_path, [], None, CUT, "c" * 64)
    assert st["lock_sha256"] == "c" * 64 and st["integrity"] == ["RECORD_UNAVAILABLE"]
    rec = R.record(tmp_path)
    st = R.state(tmp_path, [], rec, CUT, "c" * 64)
    assert st["display"] and json.loads((tmp_path / "state.json").read_text())["lock_sha256"] == "c" * 64
    st = R.state(tmp_path, [], rec, CUT, None)
    assert not st["display"] and st["integrity"] == ["LOCK_MISSING"]


def _fake_year(root: Path, year: int, rule, *, predict_year=None) -> Path:
    md = root / str(year)
    md.mkdir(parents=True, exist_ok=True)
    (md / "manifest.json").write_text(json.dumps({"predict_year": predict_year or year, "time_point": "prev", "rule": rule,
                                                   "coef": {"rule": rule}, "f": {"models": {}}}))
    return md / "manifest.json"


def test_parts_checks_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "MODELS_ROOT", tmp_path)
    m = _fake_year(tmp_path, 2027, None)
    with pytest.raises(ValueError, match="MANIFEST_NOT_REGISTERED:2027"):
        R.parts(2027, {"manifest_sha256": "0" * 64, "rule": None})
    with pytest.raises(ValueError, match="RULE_NOT_REGISTERED:2027"):
        R.parts(2027, {"manifest_sha256": R.sha(m), "rule": RULE26})
    _fake_year(tmp_path, 2028, RULE26, predict_year=2027)
    with pytest.raises(ValueError, match="MANIFEST_YEAR:2028"):
        R.parts(2028)
    _fake_year(tmp_path, 2029, {**RULE26, "cap": 20.0})
    with pytest.raises(ValueError, match="RULE_INVALID:2029"):
        R.parts(2029)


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
    mroot = R.ROOT / "artifacts" / "roi_loop" / "timed-v1" / "trial-test-models"
    monkeypatch.setattr(R, "MODELS_ROOT", mroot)
    m = _fake_year(mroot, 2026, RULE26)
    try:
        lock = tmp_path / "lock.json"
        rel, mrel = str(f.relative_to(R.ROOT)), str(m.relative_to(R.ROOT))
        doc = {"years": {"2026": {"manifest_sha256": R.sha(m), "rule": RULE26}}, "files": {rel: R.sha(f), mrel: R.sha(m)},
               "sex_codes": R.SEX_CODES, "modules": R.loaded_code()}
        lock.write_text(json.dumps(doc))
        assert R.integrity(lock) == []
        assert R.integrity_of(lock)[1] == R.sha(lock)
        f.write_text("b")
        assert R.integrity(lock) == [f"SHA:{rel}"]
        f.write_text("a")
        lock.write_text(json.dumps({**doc, "years": {"2026": {"manifest_sha256": "e" * 64, "rule": RULE26}}}))
        assert R.integrity(lock) == ["LOCK_YEAR_MANIFEST:2026"]  # 登録の sha と files の sha が違う
        lock.write_text(json.dumps({k: v for k, v in doc.items() if k != "years"}))
        assert R.integrity(lock) == ["LOCK_YEARS_INVALID"]  # パッチ前の形の lock では動かない
        lock.write_text(json.dumps(doc))
        monkeypatch.setattr(R, "loaded_code", lambda: ["scripts/new_dep.py"])
        assert R.integrity(lock)[0].startswith("LOCK_MODULES_CHANGED")
        assert R.integrity(tmp_path / "none.json") == ["LOCK_MISSING"]
    finally:
        f.unlink()
        m.unlink()
        m.parent.rmdir()
        mroot.rmdir()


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
    R._write_lines_atomic(d / "settle.jsonl", [{"decision_id": "a", "horse": 3, "refund": False, "return": 350.0},
                                               {"decision_id": "b", "horse": 3, "refund": True, "return": 0.0}])
    rec = R.record(tmp_path, since=DAY)
    assert (rec["bets"], rec["hits"], rec["refunds"], rec["pending"], rec["return"]) == (1, 1, 1, 1, 350.0)


# ---------- Codex レビュー(2026-12-15・パッチ)の指摘 ----------
def test_integrity_catches_registry_rule_differing_from_manifest(tmp_path, monkeypatch):
    """manifest は変えずに、登録の規則だけを別の候補に書き換えた lock は整合で止まる(判断の無い cycle でも)。"""
    mroot = R.ROOT / "artifacts" / "roi_loop" / "timed-v1" / "trial-test-models2"
    monkeypatch.setattr(R, "MODELS_ROOT", mroot)
    m = _fake_year(mroot, 2026, RULE26)
    try:
        lock = tmp_path / "lock.json"
        rel = str(m.relative_to(R.ROOT))
        doc = {"years": {"2026": {"manifest_sha256": R.sha(m), "rule": RULE26}}, "files": {rel: R.sha(m)},
               "sex_codes": R.SEX_CODES, "modules": R.loaded_code()}
        lock.write_text(json.dumps(doc))
        assert R.integrity(lock) == []
        lock.write_text(json.dumps({**doc, "years": {"2026": {"manifest_sha256": R.sha(m), "rule": R.RULES[18]}}}))
        assert R.integrity(lock) == ["LOCK_YEAR_RULE:2026"]
        monkeypatch.setattr(R, "LOCK", lock)
        assert R.cycle(CUT - dt.timedelta(hours=5), tmp_path / "out")["display"] is False
    finally:
        m.unlink()
        m.parent.rmdir()
        mroot.rmdir()


def test_manifest_rule_key_required(tmp_path):
    base = {"predict_year": 2027, "time_point": "prev", "rule": None, "coef": {"rule": None}}
    assert R.manifest_rule(base, 2027) is None  # 明示の null は買わない年
    for bad in ({k: v for k, v in base.items() if k != "rule"}, {**base, "coef": {}}, {**base, "predict_year": 2027.0},
                {**base, "rule": RULE26, "coef": {"rule": {**RULE26, "cap": 20.0}}}):
        with pytest.raises(ValueError, match="RULE_MISSING|RULE_INVALID|MANIFEST_YEAR"):
            R.manifest_rule(bad, 2027)


def test_write_lock_refuses_to_drop_years(_lock26, monkeypatch):
    monkeypatch.setattr(R, "_warm", lambda years: pytest.fail("年を外す lock は作り始めない"))
    with pytest.raises(ValueError, match=r"LOCK_WOULD_DROP_YEARS:\[2026\]"):
        R.write_lock([2027])


@pytest.mark.parametrize("row", [{"picks": [2, 2]}, {"picks": ["2"]}, {"picks": [2.0]}, {"picks": [5, 2]}, {"pick": True},
                                 {"picks": [0]}])
def test_row_picks_rejects_bad_horses(row):
    with pytest.raises(ValueError, match="PICKS_INVALID"):
        R.row_picks(row)


def test_duplicate_or_bad_settlements_stop_settle_and_record(tmp_path, monkeypatch):
    d = tmp_path / DAY.isoformat()
    _published(d, [{"race_id": "r1", "decision_id": "a", "status": "OK", "pick": None, "picks": [2, 5]}])
    s = {"race_id": "r1", "date": DAY.isoformat(), "decision_id": "a", "horse": 2, "refund": False, "return": 450.0}
    for rows in ([s, {**s, "return": 0.0}], [{**s, "return": -1.0}], [{**s, "refund": True}], [{**s, "horse": "2"}]):
        R._write_lines_atomic(d / "settle.jsonl", rows)
        monkeypatch.setattr(R.ST, "results", lambda day: pytest.fail("精算の行が壊れていれば DB を読まない"))
        with pytest.raises(ValueError, match="SETTLE_"):
            R.settle(DAY, tmp_path)
        with pytest.raises(ValueError, match="SETTLE_"):
            R.record(tmp_path, since=DAY)


def test_no_bet_year_cycle_neither_fetches_nor_decides(tmp_path, monkeypatch, _lock26):
    doc = json.loads(_lock26.read_text())
    doc["years"]["2027"] = {"manifest_sha256": "b" * 64, "rule": None}
    _lock26.write_text(json.dumps(doc))
    monkeypatch.setattr(R, "config", lambda: {"fetch": True})
    monkeypatch.setattr(R, "fetch", lambda *a: pytest.fail("買わない年は取得しない"))
    monkeypatch.setattr(R, "decide_day", lambda *a, **k: pytest.fail("買わない年は判断しない"))
    monkeypatch.setattr(R, "candidates", lambda day, out: {"KYI": [1], "BAC": [1], "UKC": [1]})
    day = dt.date(2027, 1, 5)
    for now in (R.cutoff_of(day) - dt.timedelta(hours=4), R.cutoff_of(day) + dt.timedelta(minutes=5),
                R.cutoff_of(day) + dt.timedelta(minutes=40)):
        R._day_step(day, now, tmp_path, {})
    assert not (tmp_path / day.isoformat()).exists()


def test_new_year_eve_before_registration_writes_nothing(tmp_path, monkeypatch):
    """12/31 の夜: 翌日(2027 年)が未登録なら、取得も判断も「逃した」の記録もしない(登録の後に普通に判断できる)。"""
    monkeypatch.setattr(R, "config", lambda: {"fetch": True})
    monkeypatch.setattr(R, "fetch", lambda *a: pytest.fail("未登録の年は取得しない"))
    monkeypatch.setattr(R, "candidates", lambda day, out: {"KYI": [1], "BAC": [1], "UKC": [1]})
    for day in (dt.date(2027, 1, 1), dt.date(2027, 1, 4)):
        for now in (R.cutoff_of(day) - dt.timedelta(hours=3), R.cutoff_of(day) + dt.timedelta(minutes=40)):
            R._day_step(day, now, tmp_path, {})
        assert not (tmp_path / day.isoformat()).exists()
