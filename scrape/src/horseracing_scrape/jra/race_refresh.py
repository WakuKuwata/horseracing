"""One race's 変更情報 and 成績 from the official site, each as ONE audited job
(r9-prereq.md §1, 2026-11-15).

With netkeiba stopped (178 R9) the ops race refresh still has to do what netkeiba's entries and
result pages did for it. ``race_odds.refresh_race_win_odds`` already covers the 単複 page (odds and
body weights). This module adds the other two pieces in the same shape — the existing parsers and
writers, scoped to one race:

* ``refresh_race_changes``: the day's 変更情報 page (one request) → ``apply_jra_changes`` for this
  race only (post_time / 取消・除外 / 騎手変更 through the transition table);
* ``refresh_race_results``: the venue's 成績 page (index walk + one page) → ``upsert_jra_results``
  (race-atomic first insert, laps, body weights) and ``upsert_jra_payouts`` for this race.

Neither creates race rows (entries come from JRDB the day before, or the official emergency
route). Nothing is cached or retried here (176 FR-001/FR-005); a failed walk is FAILED by
``_run_job``. The ``extra`` keys tell the caller what the page said, so the caller decides —
not the job's terminal status — whether a prediction may be queued (codex 2026-11-15)."""

from __future__ import annotations

import datetime

from horseracing_db.enums import Source
from sqlalchemy.orm import Session

from ..models import ParseError
from ..pipeline import JobSummary, _run_job
from ..upsert import Counts
from .models import KIND_CHANGES
from .navigate import CHANGES_CNAME, CHANGES_URL, Walker
from .parse.changes import parse_changes
from .parse.results import parse_results_day
from .upsert_jra import apply_jra_changes, upsert_jra_payouts, upsert_jra_results

JRA = Source.JRA_OFFICIAL


def refresh_race_changes(
    session: Session, race_id: str, *, fetcher, race_date: datetime.date
) -> JobSummary:
    """The day's 変更情報 → this race's changes, as one ``jra_changes`` job (scope=race).

    ``extra["changes_page_ok"] = 1`` when the page was fetched and parsed for ``race_date``
    (whether or not it lists this race: no change is a valid answer)."""

    sent_before = getattr(fetcher, "requests_sent", 0)

    def work(job_id) -> Counts:
        resp = fetcher.post(CHANGES_URL, CHANGES_CNAME, kind=KIND_CHANGES)
        try:
            changes = parse_changes(resp.text, expected_date=race_date)
        except ParseError as exc:
            c = Counts(errors=1)
            c.error_messages.append(f"{race_id}: 変更情報: {exc}")
            c.extra["requests_sent"] = getattr(fetcher, "requests_sent", 0) - sent_before
            return c
        mine = [ch for ch in changes if ch.race_id == race_id]
        c = apply_jra_changes(
            session, mine, observed_at=resp.fetched_at, job_id=job_id, race_ids=[race_id]
        )
        c.extra["changes_page_ok"] = 1
        c.extra["changes_for_race"] = len(mine)
        c.extra["requests_sent"] = getattr(fetcher, "requests_sent", 0) - sent_before
        return c

    return _run_job(
        session,
        job_type="jra_changes",
        scope="race",
        scope_value=race_id,
        source=JRA,
        work=work,
        pass_job_id=True,
    )


def refresh_race_results(
    session: Session, race_id: str, *, fetcher, race_date: datetime.date
) -> tuple[JobSummary, JobSummary | None]:
    """The venue's 成績 page → this race's results (``jra_results``) and payouts (``jra_payouts``),
    both scope=race. The payouts job runs only when the page carries the race as published.

    ``extra`` of the results job: ``race_published`` (1/0), ``races_not_yet`` from the page."""

    venue = race_id[4:6]
    sent_before = getattr(fetcher, "requests_sent", 0)
    found: dict = {}

    def work_results(job_id) -> Counts:
        walker = Walker(fetcher, date=race_date)
        agg = Counts()
        pages = walker.day_pages("results", venue=venue)
        if not pages:
            agg.skipped += 1
            why = "unsupported_date" if walker.report.unsupported_date else "no results page"
            agg.error_messages.append(f"{race_id}: not on the official site ({why})")
        for _day, resp in pages:
            try:
                page = parse_results_day(resp.text, expected_date=race_date)
            except ParseError as exc:
                agg.errors += 1
                agg.error_messages.append(f"{race_id}: results page {venue}: {exc}")
                continue
            block = next((b for b in page.races if b.race_id == race_id), None)
            if block is None or block.state != "published":
                agg.extra["race_published"] = 0
                agg.extra["race_state"] = block.state if block is not None else "absent"  # type: ignore[assignment]
                continue
            found["block"], found["resp"] = block, resp
            agg.extra["race_published"] = 1
            agg.merge(
                upsert_jra_results(
                    session, page, observed_at=resp.fetched_at, job_id=job_id, race_ids=[race_id]
                )
            )
        agg.extra["requests_sent"] = getattr(fetcher, "requests_sent", 0) - sent_before
        agg.extra["rewalks"] = walker.report.rewalks
        return agg

    j1 = _run_job(
        session,
        job_type="jra_results",
        scope="race",
        scope_value=race_id,
        source=JRA,
        work=work_results,
        pass_job_id=True,
    )
    if "block" not in found:
        return j1, None

    def work_payouts(job_id) -> Counts:
        block, resp = found["block"], found["resp"]
        c = upsert_jra_payouts(
            session,
            race_id,
            block.payload.payouts,
            observed_at=resp.fetched_at,
            job_id=job_id,
            html_sha256=resp.raw_sha256,
        )
        c.extra["requests_sent"] = 0
        c.extra["shared_fetch_with_jra_results"] = 1
        return c

    j2 = _run_job(
        session,
        job_type="jra_payouts",
        scope="race",
        scope_value=race_id,
        source=JRA,
        work=work_payouts,
        pass_job_id=True,
    )
    return j1, j2


__all__ = ["refresh_race_changes", "refresh_race_results"]
