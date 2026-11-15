"""2026-11-15 (r9-prereq.md §1): with ``netkeiba_enabled: false`` the race / day refresh runs the
official route instead of ending SKIPPED — 変更情報 + 単複 before the race, 成績 after it, the
forecast and the 期待回収率 recompute still queued; the 通過順 patch-up stays SKIPPED.

The official steps are covered in scrape; here they are stubs returning the JobSummary shapes the
route branches on."""

from __future__ import annotations

import datetime
import json
from dataclasses import replace

import pytest
from horseracing_db.enums import EntryStatus, JobStatus
from horseracing_db.models import Horse, IngestionJob, RaceHorse
from horseracing_scrape.netkeiba_policy import POLICY_PATH_ENV
from horseracing_scrape.pipeline import JobSummary
from sqlalchemy import select

from horseracing_ops import official_refresh as O
from horseracing_ops import runner
from horseracing_ops.enqueue import enqueue_race
from tests._synth import mark_finished, seed_race

pytestmark = pytest.mark.integration

RID = "202605050401"
JST = datetime.timezone(datetime.timedelta(hours=9))
FAKE = object()


@pytest.fixture(autouse=True)
def _netkeiba_off(tmp_path, monkeypatch):
    p = tmp_path / "policy.json"
    p.write_text(json.dumps({"netkeiba_enabled": False}), encoding="utf-8")
    monkeypatch.setenv(POLICY_PATH_ENV, str(p))
    monkeypatch.setattr(
        runner, "CONFIG",
        replace(runner.CONFIG, predict_on_refresh=True, expected_return_on_refresh=True),
    )


def _summ(job_type, status=JobStatus.SUCCEEDED, written=0, **extra):
    errors = 1 if status in (JobStatus.FAILED, JobStatus.PARTIAL) else 0
    return JobSummary(job_type, RID, written, written, 0, errors, status, dict(extra))


def _stubs(monkeypatch, *, changes=None, odds=None, results=None):
    calls = []

    def ch(session, race_id, *, fetcher, race_date):
        calls.append("changes")
        return changes or _summ("jra_changes", changes_page_ok=1)

    def od(session, race_id, *, fetcher, race_date):
        calls.append("odds")
        return odds or _summ("jra_odds", written=18, odds_written_races=1)

    def rs(session, race_id, *, fetcher, race_date):
        calls.append("results")
        return results or (_summ("jra_results", written=16, race_published=1),
                           _summ("jra_payouts", written=8))

    monkeypatch.setattr(O, "refresh_race_changes", ch)
    monkeypatch.setattr(O, "refresh_race_win_odds", od)
    monkeypatch.setattr(O, "refresh_race_results", rs)

    def forecast(session, race_id, *, now, origin):
        calls.append(f"forecast:{origin}")
        return "predict-job"

    monkeypatch.setattr(runner, "enqueue_forecast_refresh", forecast)
    return calls


def _seed(session, *, post_in: datetime.timedelta, horses=True):
    now = datetime.datetime.now(datetime.UTC)
    day = (now + post_in).astimezone(JST).date()
    seed_race(session, race_id=RID, race_date=day)
    from horseracing_db.models import Race

    session.get(Race, RID).post_time = now + post_in
    if horses:
        session.merge(Horse(horse_id="2023100001", horse_name="H1", data_source="jrdb"))
        session.merge(RaceHorse(race_id=RID, horse_id="2023100001", horse_number=1,
                                entry_status=EntryStatus.STARTED))
    session.commit()


def _run(session, origin="manual_ui"):
    job, _ = enqueue_race(session, RID, origin=origin)
    session.commit()
    runner.run_one(session, job, jra_fetcher=FAKE)
    session.refresh(job)
    return job


def _jobs(session, job_type):
    return session.scalars(select(IngestionJob).where(IngestionJob.job_type == job_type)).all()


def test_pre_race_changes_and_odds_then_forecast_and_expected_return(session, monkeypatch):
    calls = _stubs(monkeypatch)
    _seed(session, post_in=datetime.timedelta(hours=2))
    job = _run(session)
    assert calls == ["changes", "odds", "forecast:manual_ui"]
    assert job.status == JobStatus.SUCCEEDED and job.summary["route"] == "official"
    assert job.summary["odds_written_by"] == "jra_official" and job.summary["changes_page_ok"]
    assert job.summary.get("predict_job_id") == "predict-job"
    assert job.summary.get("expected_return_job_id") and _jobs(session, "expected_return")


def test_no_forecast_when_the_changes_page_was_not_read(session, monkeypatch):
    _stubs(monkeypatch, changes=_summ("jra_changes", JobStatus.FAILED))
    _seed(session, post_in=datetime.timedelta(hours=2))
    job = _run(session)
    assert job.status == JobStatus.FAILED and "predict_job_id" not in job.summary


def test_odds_not_adopted_is_partial_without_expected_return(session, monkeypatch):
    _stubs(monkeypatch, odds=_summ("jra_odds", JobStatus.SKIPPED))
    _seed(session, post_in=datetime.timedelta(hours=2))
    job = _run(session)
    assert job.status == JobStatus.PARTIAL and job.summary["odds_written_by"] is None
    assert job.summary.get("predict_job_id")  # entries + changes are enough for the forecast
    assert not _jobs(session, "expected_return")


def test_after_post_time_results_first_and_no_odds_or_forecast(session, monkeypatch):
    calls = _stubs(monkeypatch)
    _seed(session, post_in=-datetime.timedelta(minutes=30))
    job = _run(session)
    assert calls == ["results"] and job.summary["phase"] == "results"
    assert job.status == JobStatus.SUCCEEDED and "predict_job_id" not in job.summary


def test_result_not_yet_on_the_page_is_partial(session, monkeypatch):
    _stubs(monkeypatch, results=(_summ("jra_results", race_published=0), None))
    _seed(session, post_in=-datetime.timedelta(minutes=15))
    job = _run(session)
    assert job.status == JobStatus.PARTIAL and job.summary["result_published"] is False


def test_settled_race_with_payouts_fetches_nothing(session, monkeypatch):
    from horseracing_db.models import OfficialWinPayout

    calls = _stubs(monkeypatch)
    _seed(session, post_in=-datetime.timedelta(hours=3))
    mark_finished(session, race_id=RID)
    session.merge(OfficialWinPayout(race_id=RID, horse_number=1, payout_yen=230,
                                    observed_at=datetime.datetime.now(datetime.UTC)))
    session.commit()
    job = _run(session)
    assert calls == [] and job.status == JobStatus.SUCCEEDED


def test_no_entry_rows_fails_without_requests(session, monkeypatch):
    calls = _stubs(monkeypatch)
    _seed(session, post_in=datetime.timedelta(hours=2), horses=False)
    job = _run(session)
    assert calls == [] and job.status == JobStatus.FAILED and job.summary["reason"] == "no_entries"


def test_official_route_unavailable_fails(session, monkeypatch):
    _stubs(monkeypatch)
    _seed(session, post_in=datetime.timedelta(hours=2))
    job, _ = enqueue_race(session, RID, origin="manual_ui")
    session.commit()
    runner.run_one(session, job, jra_fetcher=None)
    session.refresh(job)
    assert job.status == JobStatus.FAILED and job.summary["reason"] == "jra_unavailable"


def test_corner_backfill_stays_skipped(session, monkeypatch):
    calls = _stubs(monkeypatch)
    _seed(session, post_in=-datetime.timedelta(days=1))
    mark_finished(session, race_id=RID)
    job = _run(session, origin="corner_backfill")
    assert calls == [] and job.status == JobStatus.SKIPPED
    assert job.summary["reason"] == "netkeiba_disabled"


def test_day_lists_races_from_the_db(session):
    _seed(session, post_in=datetime.timedelta(hours=2))
    from horseracing_db.models import Race

    day = session.get(Race, RID).race_date
    job = IngestionJob(source="netkeiba", job_type="refresh_day", scope="date",
                       scope_value=day.isoformat(), status=JobStatus.RUNNING, summary={})
    session.add(job)
    session.commit()
    runner.run_day(session, job)
    assert job.status == JobStatus.SUCCEEDED and job.summary["race_ids"] == [RID]
    assert job.summary["route"] == "official" and job.summary["corner_backfill"] == 0
    empty = IngestionJob(source="netkeiba", job_type="refresh_day", scope="date",
                         scope_value="2030-01-05", status=JobStatus.RUNNING, summary={})
    session.add(empty)
    session.commit()
    runner.run_day(session, empty)
    assert empty.status == JobStatus.SKIPPED and empty.summary["reason"] == "no_races_in_db"
