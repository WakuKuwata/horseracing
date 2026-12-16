"""formal_f.py のテスト(取得なし)。保存済みの 12-06 の確定版 SED のバイトを返す偽の取得器で、187 と同じ受領・control の遷移になるか。

  live/.venv/bin/python -m pytest scripts/roi_loop/timed_v1/test_formal_f.py -q
(DB と 184 の履歴を読む。保存済みのバイトが無い環境では飛ばす。)
"""
from __future__ import annotations

import contextlib
import datetime as dt
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("formal_f", HERE / "formal_f.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)

DAY = dt.date(2026, 12, 6)
REAL = F.FORMAL / DAY.isoformat()
pytestmark = pytest.mark.skipif(not (REAL / "source.json").exists(), reason="no saved 12-06 receipt")


def _real():
    doc = json.loads((REAL / "source.json").read_text())
    return doc, Path(doc["archive_path"]).read_bytes()


class Fake:
    def __init__(self, mode, raw, name):
        self.mode, self.raw, self.name, self.requests_sent, self._before_send = mode, raw, name, 0, None

    def get(self, url):
        from horseracing_scrape.fetch import FetchRefused
        from horseracing_scrape.jrdb.errors import JrdbNotFound
        from horseracing_scrape.jrdb.fetch import source_url_sha256
        if self._before_send:
            self._before_send(url)
        self.requests_sent += 1
        if self.mode == "404":
            raise JrdbNotFound(url)
        if self.mode == "refused":
            raise FetchRefused(403, None)
        if self.mode == "boom":
            raise RuntimeError("reset")
        return type("R", (), {"raw": self.raw, "name": self.name, "url_sha256": source_url_sha256(url),
                              "fetched_at": dt.datetime.now(dt.UTC)})()


class Env(F.Env):
    approved = True
    f_days = {DAY}

    def __init__(self, root):
        self.formal, self.hold = root, root / "hold"


@pytest.fixture
def root(tmp_path_factory):
    base = F.ROOT / "artifacts/roi_loop/timed-v1"  # 187 の書き手は artifacts の外を拒む
    d = Path(__import__("tempfile").mkdtemp(prefix="test-formalf-", dir=base))
    yield d
    import shutil
    shutil.rmtree(d)


def _go(root, mode, raw=None):
    doc, real = _real()
    env = Env(root)
    with contextlib.nullcontext(Fake(mode, raw or real, doc["archive_name"])) as f:
        return F.capture_one(env, DAY, f), env


def _ctl(root):
    return json.loads((root / DAY.isoformat() / "control.json").read_text())


def test_receipt_is_the_same_as_187_and_passes_every_reader(root):
    real_doc, _ = _real()
    r, env = _go(root, "ok")
    assert r["status"] == "CAPTURED" and r["sent"] == 1
    doc = json.loads((root / DAY.isoformat() / "source.json").read_text())
    assert sorted(doc) == sorted(real_doc)
    assert {k for k in doc if doc[k] != real_doc[k]} <= {"archive_path", "member_path", "requested_at", "fetched_at", "processed_at",
                                                        "receipt_sha"}
    assert sorted(_ctl(root)) == sorted(json.loads((REAL / "control.json").read_text()))
    native, _ = env.native(DAY)
    assert F._p()._source_replay(root / DAY.isoformat() / "source.json", native, env.now, dt.date(2026, 12, 16))[0]["kind"] == "SED"
    R = F._run()
    old, R.D.FORMAL = R.D.FORMAL, root
    try:
        assert F.verify(env, [DAY])[DAY.isoformat()] == {"source": True, "timed": True, "limited_daily": True, "p187": True}
    finally:
        R.D.FORMAL = old
    assert _go(root, "ok")[0] == {"day": DAY.isoformat(), "status": "ALREADY_CAPTURED", "sent": 0}


def test_not_published_then_captured(root):
    assert _go(root, "404")[0]["status"] == "NOT_PUBLISHED"
    assert _go(root, "ok")[0]["status"] == "CAPTURED" and _ctl(root)["attempts"] == 2


def test_db_mismatch_is_not_sealed_and_stays_retryable(root):
    _, real = _real()
    with zipfile.ZipFile(io.BytesIO(real)) as z:
        name = [n for n in z.namelist() if n.upper().startswith("SED")][0]
        body = z.read(name)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, body[len(body.split(b"\r\n")[0]) + 2:])
    r, _ = _go(root, "ok", buf.getvalue())
    assert r["status"] == "NOT_SEALED" and "DB_NOT_IN_SED:1/" in r["reason"]
    assert not (root / DAY.isoformat() / "source.json").exists() and _ctl(root)["status"] == "NOT_PUBLISHED_DETAIL"
    assert not (root / DAY.isoformat() / "attempts").exists()  # 検査に落ちたものは limited・daily が読む attempts/ に置かない
    assert list((root / "hold" / DAY.isoformat()).glob("*/SED*.txt"))
    assert _go(root, "ok")[0]["status"] == "CAPTURED"


@pytest.mark.parametrize("mode,reason", [("refused", "PAST_SUPPLIER_REFUSED"), ("boom", "PAST_CAPTURE_UNCONFIRMED")])
def test_refusal_and_unconfirmed_are_terminal(root, mode, reason):
    assert _go(root, mode)[0]["status"] == "TERMINAL"
    assert _ctl(root)["status"] == "TERMINAL" and _ctl(root)["reason"] == reason
    with pytest.raises(Exception, match="F_CONTROL_NOT_SENDABLE"):
        _go(root, "ok")


def test_four_attempts_at_most(root):
    for _ in range(4):
        assert _go(root, "404")[0]["status"] == "NOT_PUBLISHED"
    with pytest.raises(Exception, match="F_CONTROL_NOT_SENDABLE"):
        _go(root, "ok")


def test_check_refuses_before_formal_time():
    out = F.check(Env(F.FORMAL), [dt.date(2026, 12, 26), dt.date(2026, 12, 27)])
    if dt.datetime.now(F.JST) < dt.datetime(2026, 12, 31, 16, tzinfo=F.JST):
        assert "NOT_FORMAL_YET:2026-12-26" in out["problems"]
    assert F.formal_from(dt.date(2026, 12, 26)) == F.formal_from(dt.date(2026, 12, 27)) == dt.datetime(2026, 12, 31, 16, tzinfo=F.JST)


def test_send_ok_refuses_without_approval_or_outside_f(root):
    env = Env(root)
    env.approved = False
    with pytest.raises(Exception, match="F_APPROVAL_REQUIRED"):
        F.send_ok(env, DAY)
    env.approved, env.f_days = True, F.F_DAYS
    with pytest.raises(Exception, match="F_ONLY"):
        F.send_ok(env, DAY)


def test_db_rows_are_checked_both_ways(root, monkeypatch):
    """DB が SED の一部しか持たないとき(逆向き)と、開催場が公式の暦と違うときにも封をしない。"""
    env = Env(root)
    full = env.db_rows(DAY)
    part = full[full.race_id != full.race_id.iloc[0]]  # 1 レース分が DB に無い
    monkeypatch.setattr(Env, "db_rows", lambda self, d: part)
    r, _ = _go(root, "ok")
    assert r["status"] == "NOT_SEALED" and "SED_NOT_IN_DB" in r["reason"]
    one = full[full.race_id.str[4:6] == full.race_id.str[4:6].iloc[0]]  # 1 場分しか DB に無い
    monkeypatch.setattr(Env, "db_rows", lambda self, d: one)
    r, _ = _go(root, "ok")
    assert "DB_VENUES" in r["reason"]


def test_crossing_copy_is_pinned_to_crossing219():
    patch = (F.ROOT / "scripts/rollover219/crossing.patch").read_text()
    assert F.PAST_SHA in patch and "+        \"        and BASE_THROUGH < day\\n\"," in patch
