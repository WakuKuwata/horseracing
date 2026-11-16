"""180 T035 / T032: the rendered plist (absolute paths, process group, no credentials) and the
test mode's guards (all four arguments, never the production database, never the real wrappers)."""

from __future__ import annotations

import plistlib

from horseracing_ops.autopilot import REPO_ROOT
from horseracing_ops.autopilot import __main__ as M


def test_rendered_plist(tmp_path):
    out = M.render_plist(tmp_path / "x.plist")
    doc = plistlib.loads(out.read_bytes())
    assert doc["Label"] == "jp.horseracing.source-autopilot"
    assert doc["ProgramArguments"][0] == str(REPO_ROOT / "scripts" / "autopilot.sh")
    assert doc["StartInterval"] == 600 and doc["RunAtLoad"] is True
    assert doc["AbandonProcessGroup"] is False
    text = out.read_text()
    assert "@REPO@" not in text and "PASSWORD" not in text and "JRDB_MEMBER" not in text
    for v in (doc["WorkingDirectory"], doc["StandardOutPath"], doc["StandardErrorPath"]):
        assert v.startswith("/")


def test_test_mode_needs_all_arguments(tmp_path, capsys):
    assert M.main(["tick", "--now", "2026-11-21T10:00:00+09:00"]) == 2


def test_test_mode_refuses_the_production_database(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://prod/horseracing")
    rc = M.main(["tick", "--now", "2026-11-21T10:00:00+09:00",
                 "--database-url", "postgresql+psycopg://prod/horseracing",
                 "--commands-dir", str(tmp_path), "--state-dir", str(tmp_path)])
    assert rc == 2


def test_test_mode_executor_is_the_fixture_one(tmp_path, monkeypatch):
    seen = {}

    def fake_run_tick(deps, *, record=False):
        seen["deps"] = deps
        from horseracing_ops.autopilot.tick import TickResult

        return TickResult("x", 0, {"tick_id": "x"})

    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://prod/horseracing")
    monkeypatch.setattr(M, "run_tick", fake_run_tick)
    rc = M.main(["tick", "--now", "2026-11-21T10:00:00+09:00",
                 "--database-url", "postgresql+psycopg://test/db",
                 "--commands-dir", str(tmp_path), "--state-dir", str(tmp_path)])
    deps = seen["deps"]
    assert rc == 0 and type(deps.executor).__name__ == "FixtureExecutor"
    assert deps.executor.env["DATABASE_URL"] == "postgresql+psycopg://test/db"
    assert deps.executor.resolve("jrdb_ops.sh") is None  # the real wrapper is never resolved
