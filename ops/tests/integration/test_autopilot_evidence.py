"""180 T020: the evidence the stages read, from a real (test) DB, inside a READ ONLY transaction
(any write would raise) — codex tasks #6."""

from __future__ import annotations

import datetime

import pytest
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot import evidence as E
from tests.autopilot_seed import jrdb_file, provenance, refresh_job, results, seed_day, t

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)


def test_read_day(engine, session, tmp_path):
    a, b = seed_day(session, D, 2)
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])
    jrdb_file(session, "HJC", D, "held")
    provenance(session, a, "race_static", "jrdb")
    provenance(session, b, "race_static", "netkeiba")
    results(session, a, corners=True)
    results(session, b, corners=False, source="netkeiba")
    # a 競走中止 horse without corners does not make race a incomplete
    session.execute(text("UPDATE race_results SET finish_order = NULL, corner_orders = NULL, "
                         "result_status = 'stopped' WHERE race_id = :r AND horse_id LIKE '%3'"),
                    {"r": a})
    session.commit()
    refresh_job(session, a, started=t(D, 9, 10))
    sf = sessionmaker(bind=engine)
    with sf() as s:
        s.execute(text("SET TRANSACTION READ ONLY"))
        ev = E.read_day(s, D, artifacts=tmp_path)
        s.rollback()
    assert set(ev.races) == {a, b} and ev.races[a] == t(D, 10)
    assert ev.current("KYI").applied_races() == {a, b}
    assert ev.has_status(("HJC",), "held")
    assert ev.race_static_jrdb == {a}
    assert ev.results_rows == {a, b} and ev.corners_ok == {a}
    assert ev.results_source == {a: "jra_official", b: "netkeiba"}
    assert ev.refresh_jobs[a][0].summary["odds_written_by"] == "jra_official"
    assert ev.jra_results_running is False
    assert ev.persons_ready is None  # no KYI text under the (empty) artifacts dir


def test_days_and_masters(engine, session):
    seed_day(session, D, 1)
    jrdb_file(session, "KYI", D + datetime.timedelta(days=1), "fetched")
    jrdb_file(session, "KZA", D, "fetched")
    with sessionmaker(bind=engine)() as s:
        assert E.race_days(s, D - datetime.timedelta(days=1), D) == {D}
        assert E.jrdb_days(s, D, D + datetime.timedelta(days=2)) == {D + datetime.timedelta(days=1)}
        assert E.masters_present(s, D) == {"KZA": True, "CZA": False}


def test_running_jra_results_is_seen(engine, session):
    from horseracing_db.models import IngestionJob

    seed_day(session, D, 1)
    session.add(IngestionJob(source="jra_official", job_type="jra_results", scope="date",
                             scope_value=D.isoformat(), status="running"))
    session.commit()
    with sessionmaker(bind=engine)() as s:
        assert E.read_day(s, D, artifacts=E.Path("/nonexistent")).jra_results_running
