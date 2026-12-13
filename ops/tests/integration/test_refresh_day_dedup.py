"""A second 「この日を更新」 press while that day's refresh is queued or running reuses it.

2026-12-13: two presses four minutes apart ran two 36-race native refreshes side by side; they held
the shared JRA official slot for 37 minutes and the pre-post predictions missed their windows.
"""

from __future__ import annotations

import datetime
import threading

import pytest
from horseracing_db.enums import JobStatus
from horseracing_db.models import IngestionJob
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from horseracing_ops import JOB_TYPE_DAY
from horseracing_ops.enqueue import DAY_RUNNING_REUSE_SECONDS, enqueue_day_parent

pytestmark = pytest.mark.integration

DATE = datetime.date(2024, 12, 28)


def _day_jobs(session, date=DATE) -> int:
    return session.scalar(
        select(func.count()).select_from(IngestionJob)
        .where(IngestionJob.job_type == JOB_TYPE_DAY)
        .where(IngestionJob.scope_value == date.isoformat())
    )


def _now():
    return datetime.datetime.now(datetime.UTC)


def test_queued_parent_is_reused(session):
    first = enqueue_day_parent(session, DATE)
    session.commit()
    second = enqueue_day_parent(session, DATE)
    session.commit()

    assert second.ingestion_job_id == first.ingestion_job_id
    assert second.trace_id == first.trace_id
    assert _day_jobs(session) == 1


def test_running_parent_is_reused(session):
    first = enqueue_day_parent(session, DATE)
    first.status = JobStatus.RUNNING
    first.started_at = _now() - datetime.timedelta(minutes=4)
    session.commit()

    second = enqueue_day_parent(session, DATE)
    session.commit()

    assert second.ingestion_job_id == first.ingestion_job_id
    assert _day_jobs(session) == 1


def test_stranded_running_parent_is_not_reused(session):
    stranded = enqueue_day_parent(session, DATE)
    stranded.status = JobStatus.RUNNING
    stranded.started_at = _now() - datetime.timedelta(seconds=DAY_RUNNING_REUSE_SECONDS + 60)
    session.commit()

    fresh = enqueue_day_parent(session, DATE)
    session.commit()

    assert fresh.ingestion_job_id != stranded.ingestion_job_id
    assert fresh.status == JobStatus.QUEUED
    assert _day_jobs(session) == 2


@pytest.mark.parametrize(
    "finished", [JobStatus.SUCCEEDED, JobStatus.PARTIAL, JobStatus.FAILED, JobStatus.SKIPPED]
)
def test_finished_parent_is_not_reused(session, finished):
    done = enqueue_day_parent(session, DATE)
    done.status = finished
    done.completed_at = _now()
    session.commit()

    again = enqueue_day_parent(session, DATE)
    session.commit()

    assert again.ingestion_job_id != done.ingestion_job_id
    assert _day_jobs(session) == 2


def test_force_is_raised_onto_a_queued_parent(session):
    first = enqueue_day_parent(session, DATE)
    session.commit()
    assert first.summary["force"] is False

    forced = enqueue_day_parent(session, DATE, force=True)
    session.commit()

    assert forced.ingestion_job_id == first.ingestion_job_id
    assert forced.summary["force"] is True


def test_force_does_not_start_a_second_running_day(session):
    running = enqueue_day_parent(session, DATE)
    running.status = JobStatus.RUNNING
    running.started_at = _now()
    session.commit()

    forced = enqueue_day_parent(session, DATE, force=True)
    session.commit()

    assert forced.ingestion_job_id == running.ingestion_job_id
    assert forced.summary["force"] is False  # already consumed by the worker
    assert _day_jobs(session) == 1


def test_other_dates_are_independent(session):
    a = enqueue_day_parent(session, DATE)
    b = enqueue_day_parent(session, DATE + datetime.timedelta(days=1))
    session.commit()

    assert a.ingestion_job_id != b.ingestion_job_id


def test_two_posts_answer_with_one_batch(client, session):
    url = f"/ops/v1/days/{DATE.isoformat()}/refresh"
    first = client.post(url)
    second = client.post(url)

    assert first.status_code == second.status_code == 202
    assert first.json()["trace_id"] == second.json()["trace_id"]
    assert _day_jobs(session) == 1


def test_running_parent_without_started_at_is_reused(session):
    odd = enqueue_day_parent(session, DATE)
    odd.status = JobStatus.RUNNING
    odd.started_at = None
    session.commit()

    again = enqueue_day_parent(session, DATE)
    session.commit()

    assert again.ingestion_job_id == odd.ingestion_job_id


def test_running_parent_just_inside_the_reuse_window_is_reused(session):
    running = enqueue_day_parent(session, DATE)
    running.status = JobStatus.RUNNING
    running.started_at = _now() - datetime.timedelta(seconds=DAY_RUNNING_REUSE_SECONDS - 60)
    session.commit()

    again = enqueue_day_parent(session, DATE)
    session.commit()

    assert again.ingestion_job_id == running.ingestion_job_id


def test_a_later_unforced_press_keeps_force_and_other_summary_keys(session):
    first = enqueue_day_parent(session, DATE)
    first.summary = {**first.summary, "note": "kept"}
    session.commit()
    enqueue_day_parent(session, DATE, force=True)
    session.commit()

    later = enqueue_day_parent(session, DATE)
    session.commit()

    assert later.summary == {"force": True, "note": "kept"}


def test_concurrent_presses_create_one_parent(engine):
    """Two transactions: the second waits on the advisory lock, then sees the first's row."""
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as a, factory() as b:
        first = enqueue_day_parent(a, DATE)  # holds refresh_day:{date} until commit

        result = {}

        def press():
            result["job"] = enqueue_day_parent(b, DATE)
            b.commit()

        worker = threading.Thread(target=press)
        worker.start()
        worker.join(timeout=1.0)
        assert worker.is_alive(), "the second press must wait for the first transaction"

        a.commit()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        assert result["job"].ingestion_job_id == first.ingestion_job_id
        assert _day_jobs(a) == 1


def test_a_rolled_back_press_leaves_room_for_the_next(engine):
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as a, factory() as b:
        enqueue_day_parent(a, DATE)

        result = {}

        def press():
            result["job"] = enqueue_day_parent(b, DATE)
            b.commit()

        worker = threading.Thread(target=press)
        worker.start()
        worker.join(timeout=1.0)
        a.rollback()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        assert result["job"].status == JobStatus.QUEUED
        assert _day_jobs(b) == 1
