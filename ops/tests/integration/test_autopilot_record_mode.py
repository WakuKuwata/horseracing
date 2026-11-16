"""180 T033 (FR-022・codex tasks #6): record mode sends no request, starts no process, queues no
job and writes nothing to the DB, and still records every stage's verdict; the switches turn
every stage to ``disabled``."""

from __future__ import annotations

import datetime
import json
import socket
import subprocess

import pytest
from sqlalchemy import text

from horseracing_ops.autopilot import STAGES
from horseracing_ops.autopilot.policy import AutopilotPolicy
from horseracing_ops.autopilot.tick import TickDeps, run_tick
from tests.autopilot_seed import jrdb_file, seed_day, t

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)


def _policy(**kw):
    base = dict(enabled=True, mode="record", stages={s: True for s in STAGES},
                collection_paused=False, netkeiba_enabled=True)
    base.update(kw)
    return AutopilotPolicy(**base)


def _counts(session):
    return {
        tbl: session.execute(text(f"SELECT count(*) FROM {tbl}")).scalar_one()
        for tbl in ("ingestion_jobs", "jrdb_files", "race_results", "races")
    }


@pytest.fixture
def guarded(monkeypatch, engine):
    db_port = engine.url.port
    real = socket.create_connection

    def only_db(address, *a, **kw):
        if address[1] != db_port:
            raise AssertionError(f"external connection attempted: {address}")
        return real(address, *a, **kw)

    def no_process(*a, **kw):
        raise AssertionError("a process was started in record mode")

    def no_enqueue(*a, **kw):
        raise AssertionError("enqueue_race called in record mode")

    monkeypatch.setattr(socket, "create_connection", only_db)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setattr("horseracing_ops.enqueue.enqueue_race", no_enqueue)
    monkeypatch.setattr("horseracing_ops.autopilot.actions.enqueue_refresh", no_enqueue)


def _deps(engine, tmp_path, policy, now, sent):
    return TickDeps(
        database_url=engine.url.render_as_string(hide_password=False),
        state_dir=tmp_path / "state",
        artifacts=tmp_path / "artifacts",
        policy_loader=lambda: policy,
        fingerprint=lambda: [["p", 1]],
        executor=None,
        sender=sent.append,
        clock=lambda: now,
    )


def test_record_mode_touches_nothing_and_records_every_stage(engine, session, tmp_path, guarded):
    rids = seed_day(session, D, 2)
    jrdb_file(session, "KYI", D, "applied", applied=rids)
    before = _counts(session)
    sent: list = []
    res = run_tick(_deps(engine, tmp_path, _policy(), t(D, 10, 30), sent))
    assert res.exit_code == 0
    session.expire_all()
    assert _counts(session) == before
    rec = res.record
    assert rec["mode"] == "record" and not [a for a in rec["actions"] if "enqueue" in a]
    stages = {v["stage"] for v in rec["verdicts"]}
    assert {"entries", "race_refresh", "official_results", "payouts", "sokuho", "formal",
            "masters"} <= stages
    would = [v for v in rec["verdicts"] if v["reason"] == "record_mode"]
    assert would and all("action" in v for v in would)  # what it would have done
    log = (tmp_path / "state" / f"ticks-{t(D, 10, 30):%Y%m}.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["tick_id"] == rec["tick_id"]


def test_record_flag_overrides_live_mode(engine, session, tmp_path, guarded):
    seed_day(session, D, 1)
    res = run_tick(_deps(engine, tmp_path, _policy(mode="live"), t(D, 10, 30), []), record=True)
    assert res.record["mode"] == "record"


@pytest.mark.parametrize("pol", [_policy(enabled=False), _policy(collection_paused=True)])
def test_switches_disable_every_stage(engine, session, tmp_path, guarded, pol):
    seed_day(session, D, 1)
    res = run_tick(_deps(engine, tmp_path, pol, t(D, 10, 30), []))
    assert {v["state"] for v in res.record["verdicts"]} == {"disabled"}


def test_db_down_is_exit_2_not_a_closed_day(tmp_path, guarded):
    deps = TickDeps(database_url="postgresql+psycopg://x:y@127.0.0.1:1/none",
                    state_dir=tmp_path, artifacts=tmp_path, policy_loader=lambda: _policy(),
                    fingerprint=lambda: [], executor=None, sender=lambda m: None,
                    clock=lambda: t(D, 10))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket, "create_connection", socket.create_connection)
        res = run_tick(deps)
    assert res.exit_code == 2 and res.record["error"].startswith("source_down")
