"""jrdb_get.py(取得)の単体テスト。取得部品のある live の環境で走らせる。

  live/.venv/bin/python -m pytest scripts/roi_loop/timed_v1/test_jrdb_get.py -q
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

from horseracing_scrape.fetch import FetchRefused
from horseracing_scrape.jrdb.fetch import JrdbNotFound

_spec = importlib.util.spec_from_file_location("timed_v1_jrdb_get", Path(__file__).resolve().parent / "jrdb_get.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
DAY = dt.date(2026, 12, 19)
EVE = dt.datetime(2026, 12, 18, 19, 0, tzinfo=G.JST)


def _zip(name: str, body: bytes) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, body)
    return b.getvalue()


class F:
    def __init__(self, answers):
        self.answers, self.sent = list(answers), []

    def get(self, url):
        self.sent.append(url)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return SimpleNamespace(raw=a, fetched_at=EVE)


def _log(out):
    return [json.loads(x) for x in (out / DAY.isoformat() / "fetch.jsonl").read_text().splitlines()]


def test_saves_member_and_records_sha(tmp_path):
    f = F([_zip("KYI261219.txt", b"kyi")])
    G.fetch(DAY, [("KYI", DAY)], EVE, tmp_path, fetcher=f)
    assert (tmp_path / DAY.isoformat() / "fetch" / "KYI261219.txt").read_bytes() == b"kyi"
    r = _log(tmp_path)[0]
    assert r["ok"] and r["kind"] == "KYI" and len(r["sha256"]) == 64 and "received_at" in r


def test_refusal_stops_the_rest(tmp_path):
    f = F([FetchRefused(429, "x", retry_after_s=600), _zip("BAC261219.txt", b"b")])
    G.fetch(DAY, [("KYI", DAY), ("BAC", DAY), ("UKC", DAY)], EVE, tmp_path, fetcher=f)
    assert len(f.sent) == 1
    assert _log(tmp_path) == [{"kind": "KYI", "data_date": "2026-12-19", "at": EVE.isoformat(timespec="seconds"), "ok": False, "blocked": True,
                               "error": "FetchRefused:429", "retry_after_s": 600}]


def test_not_published_keeps_going(tmp_path):
    f = F([JrdbNotFound("x"), _zip("BAC261219.txt", b"b")])
    G.fetch(DAY, [("KYI", DAY), ("BAC", DAY)], EVE, tmp_path, fetcher=f)
    assert [(r["kind"], r["ok"], r.get("error")) for r in _log(tmp_path)] == [("KYI", False, "not_published"), ("BAC", True, None)]


def test_two_members_is_an_error(tmp_path):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("UKC261219.txt", b"a")
        z.writestr("UKC261219b.txt", b"b")
    G.fetch(DAY, [("UKC", DAY)], EVE, tmp_path, fetcher=F([b.getvalue()]))
    assert _log(tmp_path)[0]["error"].startswith("ValueError:FETCH_MEMBERS")
    assert not (tmp_path / DAY.isoformat() / "fetch" / "UKC261219.txt").exists()


def _sed(details=True):
    from horseracing_scrape.jrdb.layout import sed as SL
    rec = bytearray(b"0" * (SL.LAYOUT.record_length - 2))
    for f in SL.LAYOUT.fields:
        if f.name in ("first_3f", "last_3f"):
            rec[f.start - 1:f.start - 1 + f.length] = b"345" if details else b"000"
    return bytes(rec) + b"\r\n"


class FA(F):
    def __init__(self, answers, at):
        super().__init__(answers)
        self.at = at

    def get(self, url):
        r = super().get(url)
        return SimpleNamespace(raw=r.raw, fetched_at=self.at)


def test_sed_uses_its_own_date_and_must_be_formal(tmp_path):
    sd = dt.date(2026, 12, 12)
    f = FA([_zip("SED261212.txt", _sed())], EVE)  # 12/18 19:00 は確定版の時刻(12/17 16:00〜)
    G.fetch(DAY, [("SED", sd)], EVE, tmp_path, fetcher=f)
    assert "SED261212" in f.sent[0]
    assert (tmp_path / DAY.isoformat() / "fetch" / "SED261212.txt").read_bytes() == _sed()
    assert _log(tmp_path)[0]["data_date"] == "2026-12-12" and _log(tmp_path)[0]["ok"]


def test_sed_not_formal_is_not_success(tmp_path):
    sd = dt.date(2026, 12, 12)
    G.fetch(DAY, [("SED", sd)], EVE, tmp_path, fetcher=FA([_zip("SED261212.txt", _sed(False))], EVE))  # 項目が速報のまま
    G.fetch(DAY, [("SED", sd)], EVE, tmp_path,
            fetcher=FA([_zip("SED261212.txt", _sed())], dt.datetime(2026, 12, 14, 9, 0, tzinfo=G.JST)))  # 速報の時刻
    assert [r["error"] for r in _log(tmp_path)] == ["ValueError:SED_NOT_FORMAL"] * 2
    assert not (tmp_path / DAY.isoformat() / "fetch" / "SED261212.txt").exists()


def test_allowed_needs_approval_and_eve_window(tmp_path):
    c = tmp_path / "config.json"
    c.write_text(json.dumps({"fetch": False}))
    assert not G.allowed(EVE, c)
    c.write_text(json.dumps({"fetch": True}))
    assert G.allowed(EVE, c)
    assert not G.allowed(EVE.replace(hour=18, minute=59), c)
    assert not G.allowed(EVE.replace(hour=23, minute=25), c)
    assert not G.allowed(EVE, tmp_path / "none.json")
