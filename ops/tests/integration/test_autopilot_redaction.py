"""180 T026 (FR-017): no member URL, credential value, absolute path or delivered row in the
tick record, the state file or the notices — even when a wrapper prints them."""

from __future__ import annotations

import datetime
import json

import pytest
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot.tick import run_tick
from tests.autopilot_seed import Clock, FakeWrappers, live_deps, live_policy, seed_day, t

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)
SECRET = "pw-should-never-appear"


def test_nothing_sensitive_is_written(engine, session, tmp_path, monkeypatch):
    monkeypatch.setenv("JRDB_MEMBER_PASSWORD", SECRET)
    seed_day(session, D, 1)
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    noisy = {
        "jobs": [{"reason_code": "refused_auth", "file": "KYI261121.zip",
                  "url": "https://jrdb.com/member/datazip/Kyi/2026/KYI261121.zip",
                  "files": [{"path": "/Users/x/artifacts/jrdb/KYI/20261121/KYI261121.txt",
                             "row": "1234567890ﾃｽﾄﾎｰｽ"}], "password": SECRET}],
        "error": f"refused: HTTP 401 for https://jrdb.com/member/x {SECRET}",
        "exit_code": 1,
    }
    ex = FakeWrappers(sf, {f"jrdb_ops.sh fetch {D} --kinds BAC KYI UKC": lambda s: noisy})
    sent: list = []
    deps = live_deps(engine, tmp_path, live_policy(entries=True), Clock(t(D, 16, plus=-1)), ex,
                     sent)
    run_tick(deps)
    deps.clock.now = t(D, 16, 30, plus=-1)
    run_tick(deps)
    blobs = [p.read_text() for p in (tmp_path / "state").glob("*")] + [json.dumps(sent)]
    for blob in blobs:
        assert "jrdb.com" not in blob and "http" not in blob
        assert SECRET not in blob and "/Users/x" not in blob and "ﾃｽﾄ" not in blob
