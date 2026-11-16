"""180 T053 (US4): race refreshes through the real ``enqueue_race`` — once in the window, reused
while a day-bulk job waits, an older success not reused (``force=True``), a second enqueue once."""

from __future__ import annotations

import datetime

import pytest
from horseracing_db.models import IngestionJob
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot.tick import run_tick
from tests.autopilot_seed import (
    Clock,
    FakeWrappers,
    calendar_answer,
    jrdb_file,
    live_deps,
    live_policy,
    refresh_job,
    seed_day,
    t,
)

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)
POL = live_policy(race_refresh=True)


def _jobs(session, rid):
    session.expire_all()
    return session.scalars(select(IngestionJob).where(IngestionJob.job_type == "refresh_race",
                                                      IngestionJob.scope_value == rid)).all()


def test_enqueue_window_reuse_and_retry(engine, session, tmp_path):
    (a,) = seed_day(session, D, 1, first=(12, 0))
    jrdb_file(session, "KYI", D, "applied", applied=[a])
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    refresh_job(session, a, started=t(D, 10, 50))  # an older success (before T−60)
    ex = FakeWrappers(sf, {f"jra_ops.sh calendar {D}": calendar_answer(D, [a])})
    clock = Clock(t(D, 10, 55))
    deps = live_deps(engine, tmp_path, POL, clock, ex)
    run_tick(deps)
    assert len(_jobs(session, a)) == 1  # before the window: nothing queued
    clock.now = t(D, 11, 5)
    res = run_tick(deps)
    jobs = _jobs(session, a)
    assert len(jobs) == 2  # the older success was NOT reused (force=True)
    new = [j for j in jobs if j.status == "queued"][0]
    assert new.trace_id.startswith("autopilot:") and new.summary["refresh_origin"] == "daily_bulk"
    assert any(x.get("enqueue") == "daily_bulk" for x in res.record["actions"])
    clock.now = t(D, 11, 15)
    run_tick(deps)  # in flight: no new job
    assert len(_jobs(session, a)) == 2
    new.status = "failed"
    session.merge(new)
    session.commit()
    clock.now = t(D, 11, 36)
    run_tick(deps)  # 30 min passed, not applied → the second (last) enqueue
    assert len(_jobs(session, a)) == 3
    for j in _jobs(session, a):
        if j.status == "queued":
            j.status = "failed"
    session.commit()
    clock.now = t(D, 11, 50)
    res = run_tick(deps)
    assert len(_jobs(session, a)) == 3
    v = next(v for v in res.verdicts if v.stage == "race_refresh" and v.race_id == a)
    assert v.reason == "retry_exhausted"


def test_a_waiting_day_bulk_job_is_reused(engine, session, tmp_path):
    (a,) = seed_day(session, D, 1, first=(12, 0))
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    session.add(IngestionJob(source="netkeiba", job_type="refresh_race", scope="race",
                             scope_value=a, status="queued", summary={"refresh_origin":
                                                                      "daily_bulk"}))
    session.commit()
    ex = FakeWrappers(sf, {f"jra_ops.sh calendar {D}": calendar_answer(D, [a])})
    deps = live_deps(engine, tmp_path, POL, Clock(t(D, 11, 5)), ex)
    res = run_tick(deps)
    v = next(v for v in res.verdicts if v.stage == "race_refresh" and v.race_id == a)
    assert v.reason == "in_flight" and len(_jobs(session, a)) == 1
