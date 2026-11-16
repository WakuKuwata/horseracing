"""180 T008 (research D11): every fetch target reports a ``reason_code``; the exit code keeps its
old meaning (404 → 0, a 401/403 refusal → 1). Busy (the date's version lock held) → exit 3, no
request. A fake fetcher only; nothing leaves the process."""

from __future__ import annotations

import argparse
import datetime
import io
import threading
import zipfile

import pytest

from horseracing_scrape.fetch import FetchRefused
from horseracing_scrape.jrdb.cli import run_fetch
from horseracing_scrape.jrdb.errors import JrdbNotFound
from horseracing_scrape.jrdb.fetch import FetchedFile
from horseracing_scrape.jrdb.version_lock import date_key, jrdb_version_lock
from tests._jrdb_synth import DAY, JST, shifted_results, synth_kyi_raw

pytestmark = pytest.mark.integration


def _zip(name: str, raw: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, raw)
    return buf.getvalue()


class Fake:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.requests_sent = 0

    def get(self, url, *, known=None):
        self.requests_sent += 1
        b = self.behaviour
        if isinstance(b, Exception):
            raise b
        name, raw, at = b
        return FetchedFile("sha", url.rsplit("/", 1)[-1], _zip(name, raw), at, None, None)


def _args():
    return argparse.Namespace(archive=False, date=DAY.isoformat(), kinds=["KYI"], year_from=None,
                              year_to=None)


def _run(fetcher, session_factory, tmp_path):
    return run_fetch(_args(), fetcher=fetcher, session_factory=session_factory,
                     artifacts_dir=tmp_path / "artifacts")


T0 = datetime.datetime(2026, 9, 12, 20, 0, tzinfo=JST)
DAY6 = DAY.strftime("%y%m%d")


@pytest.mark.parametrize(
    "exc,code,exit_code",
    [
        (JrdbNotFound("404"), "not_published", 0),
        (FetchRefused(401), "refused_auth", 1),
        (FetchRefused(403), "refused_auth", 1),
        (FetchRefused(429), "refused_rate", 1),
        (FetchRefused(503), "refused_rate", 1),
        (RuntimeError("boom"), "error", 1),
    ],
)
def test_failures_and_not_published(exc, code, exit_code, session_factory, tmp_path):
    r = _run(Fake(exc), session_factory, tmp_path)
    assert r.jobs[0]["reason_code"] == code
    assert r.exit_code == exit_code


def test_fetched_then_unchanged_then_held(session_factory, tmp_path):
    results = shifted_results(races=2)
    raw = synth_kyi_raw(results)
    r1 = _run(Fake((f"KYI{DAY6}.txt", raw, T0)), session_factory, tmp_path)
    assert r1.jobs[0]["reason_code"] == "fetched" and r1.exit_code == 0
    r2 = _run(Fake((f"KYI{DAY6}.txt", raw, T0 + datetime.timedelta(hours=1))), session_factory,
              tmp_path)
    assert r2.jobs[0]["reason_code"] == "unchanged"
    other = synth_kyi_raw(results[:-1])
    r3 = _run(Fake((f"KYI{DAY6}.txt", other, T0 + datetime.timedelta(hours=2))), session_factory,
              tmp_path)
    assert r3.jobs[0]["reason_code"] == "held"


def test_busy_date_is_exit_3_without_a_request(engine, session_factory, tmp_path):
    fake = Fake(JrdbNotFound("404"))
    started, release = threading.Event(), threading.Event()

    def holder():
        with jrdb_version_lock(engine, [date_key(DAY)]):
            started.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    started.wait(10)
    try:
        r = _run(fake, session_factory, tmp_path)
    finally:
        release.set()
        t.join()
    assert r.exit_code == 3 and r.error.startswith("busy: jrdb") and fake.requests_sent == 0
