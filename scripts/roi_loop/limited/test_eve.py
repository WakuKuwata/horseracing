"""eve.py・eve_get.py(前日の夜の補正)の単体テスト。送信も本番の置き場への書き込みもしない。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_eve.py -q
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eve as E
import eve_get as EG

DAY, PAST = dt.date(2027, 1, 16), dt.date(2027, 1, 9)


def at(h, m=0, day=DAY):
    return dt.datetime.combine(day, dt.time(h, m), E.JST)


EVE = DAY - dt.timedelta(days=1)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "raced", lambda d: d in (DAY, PAST))
    monkeypatch.setattr(E.MR, "cyb_file", lambda d: None)
    monkeypatch.setattr(E.MR, "_archive", lambda k, d: None)
    monkeypatch.setattr(E.D, "formal_sed_after_history", lambda until: [])
    return {k: tmp_path / k for k in ("out", "timed", "limited")}


def publish(timed, sed=None, status="PUBLISHED"):
    d = timed / DAY.isoformat()
    (d / "bundle").mkdir(parents=True, exist_ok=True)
    files = {}
    for k in ("KYI", "BAC", "UKC"):
        p = d / f"bundle/{k}.txt"
        p.write_bytes(k.encode())
        files[k] = {"file": f"bundle/{k}.txt", "sha256": hashlib.sha256(k.encode()).hexdigest()}
    r = {"status": status, "version": "timed-v1", "date": DAY.isoformat(), "bundle": {"files": files, "history": {"sed": sed or [], "ukc": []}}}
    (d / "day.json").write_text(json.dumps(r))


def put(out, kind, day):
    p = out / "fetch" / kind / (f"{day:%Y%m%d}/SED{day:%y%m%d}.txt" if kind == "SED" else f"{kind}{day:%y%m%d}.zip")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"sed")
    return p


def test_needs_are_the_three_files_only(world):
    out = world["out"]
    assert E.needs(DAY, out) == [("CYB", DAY), ("SED", PAST), ("SKB", PAST)]
    for k, d in (("CYB", DAY), ("SED", PAST), ("SKB", PAST)):
        put(out, k, d)
    assert E.needs(DAY, out) == []


def test_plan_night_then_morning(world):
    a = (world["out"], world["timed"], world["limited"])
    assert E.plan(at(19, 10, EVE), *a) == ("fetch", DAY)
    assert E.plan(at(18, 0, EVE), *a) is None and E.plan(at(0, 10), *a) is None
    publish(world["timed"])
    assert E.plan(at(23, 40, EVE), *a) == ("fetch", DAY)  # 211 は公開したが 3 つのファイルが無い
    for k, d in (("CYB", DAY), ("SED", PAST), ("SKB", PAST)):
        put(world["out"], k, d)
    assert E.plan(at(23, 40, EVE), *a) == ("make_night", DAY) == E.plan(at(0, 10), *a)
    assert E.plan(at(8, 0), *a) is None  # 朝は直前の補正の朝の作業を待つ
    m = world["limited"] / DAY.isoformat() / "morning.json"
    m.parent.mkdir(parents=True)
    m.write_text("{}")
    assert E.plan(at(8, 20), *a) == ("make_morning", DAY)
    e = world["out"] / DAY.isoformat() / "eve.json"
    e.parent.mkdir(parents=True)
    e.write_text("{}")
    assert E.plan(at(8, 20), *a) is None and E.plan(at(23, 40, EVE), *a) is None  # 1 日 1 回


def test_plan_uses_the_card_fetched_by_211(world, monkeypatch):
    monkeypatch.setattr(E, "raced", lambda d: d == PAST)
    a = (world["out"], world["timed"], world["limited"])
    assert E.plan(at(19, 10, EVE), *a) is None
    f = world["timed"] / DAY.isoformat() / "fetch/KYI270116.txt"
    f.parent.mkdir(parents=True)
    f.write_text("x")
    assert E.plan(at(19, 10, EVE), *a) == ("fetch", DAY)


def test_unpublished_day_of_211_is_not_used(world):
    publish(world["timed"], status="NO_BET_YEAR")
    assert E.timed_inputs(DAY, world["timed"]) is None


def test_night_swaps_readers_and_restores(world):
    sed = put(world["out"], "SED", PAST)
    src = world["timed"] / "own/SED270109.txt"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"sed")
    publish(world["timed"], [{"date": PAST.isoformat(), "path": str(src), "sha256": E.sha(src)}])
    keep = E.D.day_file, E.D.formal_sed_after_history, E.MR.cyb_file, E.MR._archive
    cyb = put(world["out"], "CYB", DAY)
    with E.night(DAY, E.timed_inputs(DAY, world["timed"]), world["out"], world["timed"]):
        assert E.D.day_file("KYI", DAY).read_bytes() == b"KYI" and E.D.day_file("TYB", DAY) is None
        assert E.D.formal_sed_after_history(PAST) == [(PAST, sed)]  # 流れの書庫と並んだ、同じ中身の成績
        assert E.D.formal_sed_after_history(PAST - dt.timedelta(days=1)) == []
        assert E.MR.cyb_file(DAY) == cyb
    assert (E.D.day_file, E.D.formal_sed_after_history, E.MR.cyb_file, E.MR._archive) == keep
    sed.write_bytes(b"other")
    with pytest.raises(Exception, match="EVE_SED_DIFFERS"), E.night(DAY, E.timed_inputs(DAY, world["timed"]), world["out"], world["timed"]):
        pass
    (world["timed"] / DAY.isoformat() / "bundle/KYI.txt").write_bytes(b"changed")
    with pytest.raises(Exception, match="EVE_INPUT_CHANGED:KYI"), E.night(DAY, E.timed_inputs(DAY, world["timed"]), world["out"], world["timed"]):
        pass


def test_races_marks_unusable_ones():
    def race(rid, n, **k):
        return pd.DataFrame({"race_id": rid, "horse_number": range(1, n + 1), "sex": "牡", "track_type": "芝", "k_kijun_odds": 5.0}).assign(**k)
    x = pd.concat([race("a", 6), race("b", 4), race("c", 6, k_kijun_odds=[np.nan, *[5.0] * 5]), race("d", 6), race("e", 6).iloc[1:], race("f", 6, track_type=None)], ignore_index=True)
    bac = pd.DataFrame({"race_id": ["a", "b", "c", "e", "f"], "post_min": [600.0] * 5})
    r = {v["race_id"]: v for v in E.races(DAY, x, np.arange(len(x), dtype=float), bac)}
    assert r["a"]["status"] == "OK" and r["a"]["f"] == [0, 1, 2, 3, 4, 5] and r["a"]["post_at"] == "2027-01-16T10:00+09:00"
    assert {k: r[k]["reasons"] for k in "bcdef"} == {"b": ["FIELD_UNDER_5"], "c": ["ODDS_MISSING"], "d": ["POST_UNKNOWN"], "e": ["KYI_INCOMPLETE"], "f": ["OBSTACLE"]}


def test_fetch_needs_permission_time_and_waits(world, tmp_path, monkeypatch):
    calls, cfg = [], tmp_path / "c.json"
    monkeypatch.setattr(E.subprocess, "run", lambda a, **k: calls.append(a))
    out, now = world["out"], at(19, 10, EVE)
    assert E.fetch(DAY, now, out, cfg) == 0
    cfg.write_text('{"fetch": false}')
    assert E.fetch(DAY, now, out, cfg) == 0
    cfg.write_text('{"fetch": true}')
    assert E.fetch(DAY, at(23, 25, EVE), out, cfg) == 0 and E.fetch(DAY, at(12), out, cfg) == 0 and not calls
    assert E.fetch(DAY, now, out, cfg) == 3 and calls[0][3] == "CYB:2027-01-16,SED:2027-01-09,SKB:2027-01-09"
    log = out / DAY.isoformat() / "fetch.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"kind": "CYB", "data_date": DAY.isoformat(), "at": now.isoformat(), "ok": False}) + "\n")
    assert E.fetch(DAY, now + dt.timedelta(minutes=10), out, cfg) == 2 and E.fetch(DAY, now + dt.timedelta(minutes=31), out, cfg) == 3
    log.write_text(json.dumps({"kind": "CYB", "data_date": DAY.isoformat(), "at": now.isoformat(), "ok": False, "blocked": True}) + "\n")
    assert E.fetch(DAY, now + dt.timedelta(hours=2), out, cfg) == 0


def test_cycle_stops_on_changed_code_and_records_errors(world, tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    real = E.integrity
    monkeypatch.setattr(E, "integrity", lambda code_only=True: real(lock, code_only))
    r = E.cycle(at(19, 10, EVE), world["out"])
    assert r["integrity"] == ["LOCK_MISSING"] and not json.loads((world["out"] / "state.json").read_text())["display"]
    f = "scripts/roi_loop/limited/eve.py"
    lock.write_text(json.dumps({"years": [2027], "files": {f: "0" * 64}}))
    assert E.cycle(at(19, 10, EVE), world["out"])["integrity"] == [f"SHA:{f}"]
    lock.write_text(json.dumps({"years": [2027], "files": {f: E.sha(E.ROOT / f)}}))
    monkeypatch.setattr(E, "plan", lambda now, out: ("make_night", DAY))
    monkeypatch.setattr(E, "make", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("だめ")))
    r = E.cycle(at(23, 40, EVE), world["out"])
    st = json.loads((world["out"] / "state.json").read_text())
    assert r["error"] == st["error"] == "RuntimeError:だめ" and st["display"]
    lock.write_text(json.dumps({"years": [2026], "files": {}}))
    assert E.cycle(at(23, 40, EVE), world["out"])["did"] == {}  # 登録の無い年は作らない


def zipped(**members):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, v in members.items():
            z.writestr(n.replace("_", "."), v)
    return b.getvalue()


def test_get_checks_contents_before_saving(tmp_path, monkeypatch):
    EG.save("SKB", PAST, zipped(SKB270109_txt=b"x"), at(19), tmp_path)
    assert (tmp_path / "fetch/SKB/SKB270109.zip").is_file()
    with pytest.raises(ValueError, match="MEMBERS"):
        EG.save("CYB", DAY, zipped(OTHER_txt=b"x"), at(19), tmp_path)
    ok = zipped(SED270109_txt=b"s", SRB270109_txt=b"r", SEC270109_txt=b"c")
    monkeypatch.setattr(EG.G, "formal_details", lambda b: False)
    with pytest.raises(ValueError, match="SED_NOT_FORMAL"):
        EG.save("SED", PAST, ok, at(19, 0, EVE), tmp_path)
    with pytest.raises(ValueError, match="MEMBERS"):
        EG.save("SED", PAST, zipped(SED270109_txt=b"s"), at(19, 0, EVE), tmp_path)
    assert not (tmp_path / "fetch/SED").exists()
    monkeypatch.setattr(EG.G, "formal_details", lambda b: True)
    EG.save("SED", PAST, ok, at(19, 0, EVE), tmp_path)
    assert (tmp_path / "fetch/SED/20270109/SED270109.txt").read_bytes() == b"s" and (tmp_path / "fetch/SED/20270109/archive.zip").is_file()
