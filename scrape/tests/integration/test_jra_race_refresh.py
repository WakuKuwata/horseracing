"""2026-11-15 (r9-prereq.md §1): one race's 変更情報 and 成績 from the official site as audited
race-scoped jobs — the pieces the ops refresh uses once netkeiba is stopped."""

from __future__ import annotations

import datetime

import pytest
from horseracing_db.enums import JobStatus, Source
from horseracing_db.models import IngestionJob, OfficialWinPayout, RaceResult
from sqlalchemy import func, select

from horseracing_scrape.jra.parse.changes import parse_changes
from horseracing_scrape.jra.parse.entries import parse_entries_day
from horseracing_scrape.jra.race_refresh import refresh_race_changes, refresh_race_results
from tests._jra_fake import FakeJraFetcher
from tests._netkeiba_first import netkeiba_first
from tests._seed_results176 import D as RESULTS_DAY
from tests._seed_results176 import seed_from_results
from tests.jra_fixtures import fetched_at, jra_text

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 1)
RID = "202605041111"
R1 = "202605041001"  # 10/31 東京 1R (the results fixture)


def _jobs(session, job_type):
    return session.scalars(select(IngestionJob).where(IngestionJob.job_type == job_type)).all()


def test_changes_for_one_race_as_one_job(session):
    page = parse_entries_day(jra_text("entries_tokyo_20261101.sjis.html"), expected_date=D)
    changes = parse_changes(jra_text("changes_20261101.sjis.html"), expected_date=D)
    obs = fetched_at("entries_tokyo_20261101.sjis.html")
    netkeiba_first(
        session, page, (), observed_at=obs - datetime.timedelta(hours=10), race_ids=[RID]
    )
    session.commit()
    f = FakeJraFetcher()
    s = refresh_race_changes(session, RID, fetcher=f, race_date=D)
    assert s.status == JobStatus.SUCCEEDED and s.extra["changes_page_ok"] == 1
    assert s.extra["changes_for_race"] == sum(1 for ch in changes if ch.race_id == RID)
    assert s.extra["requests_sent"] == f.requests_sent == 1
    (job,) = _jobs(session, "jra_changes")
    assert (job.source, job.scope, job.scope_value) == (Source.JRA_OFFICIAL, "race", RID)


def test_changes_page_of_another_day_is_not_ok(session):
    f = FakeJraFetcher()
    s = refresh_race_changes(session, RID, fetcher=f, race_date=D + datetime.timedelta(days=7))
    assert s.status == JobStatus.PARTIAL and "changes_page_ok" not in s.extra


def test_results_and_payouts_for_one_race(session):
    seed_from_results(session)
    f = FakeJraFetcher()
    res, pay = refresh_race_results(session, R1, fetcher=f, race_date=RESULTS_DAY)
    session.commit()
    assert res.status == JobStatus.SUCCEEDED and res.extra["race_published"] == 1
    assert res.extra.get("results_inserted_races") == 1
    assert pay is not None and pay.status == JobStatus.SUCCEEDED
    n = session.scalar(select(func.count()).select_from(RaceResult).where(RaceResult.race_id == R1))
    assert n > 0
    others = session.scalar(
        select(func.count()).select_from(RaceResult).where(RaceResult.race_id != R1)
    )
    assert others == 0  # only this race
    assert session.scalar(
        select(func.count()).select_from(OfficialWinPayout).where(OfficialWinPayout.race_id == R1)
    )
    # a second run: the result is in (race-atomic), nothing new
    res2, _ = refresh_race_results(session, R1, fetcher=FakeJraFetcher(), race_date=RESULTS_DAY)
    assert res2.extra.get("results_existing_races") == 1
