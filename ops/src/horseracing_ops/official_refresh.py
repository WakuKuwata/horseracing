"""The race / day refresh with netkeiba stopped: the official route (r9-prereq.md §1, 2026-11-15).

``runner.run_one`` / ``runner.run_day`` build netkeiba's fetcher first; with the policy's
``netkeiba_enabled: false`` that raised ``NetkeibaDisabled`` and the job ended SKIPPED — and with it
the official odds step, the prediction follow-up and the 期待回収率 recompute (178 R9 would have
stopped the screen's refresh button, the daily bulk and the forecast precompute). This module does
the same work from the official site when — and only when — netkeiba is disabled. With netkeiba
enabled nothing here runs (the runner's netkeiba path is unchanged).

One race (origin ``manual_ui`` / ``daily_bulk``):
  0. the race's entry rows must already be in the DB (JRDB's day-before ingest or the official
     emergency route creates them; this job never does) — else FAILED ``no_entries``;
  1. post time + ``RESULTS_AFTER`` passed (or post time unknown and the race date is past) →
     the venue's 成績 page first (results, laps, body weights, payouts); no odds, no forecast for a
     race whose result is in;
  2. otherwise: the day's 変更情報 (post time / 取消・除外 / 騎手変更) and the race's 単複 page
     (odds + body weights). No netkeiba fallback;
  3. the forecast is queued only when the entry rows are ready AND the 変更情報 page was read for
     the day AND the race is still result-pending — decided from those facts, not from a job's
     terminal status (codex 2026-11-15); the 期待回収率 recompute only when win odds were adopted.
  Not done: the exotic price grid and the netkeiba profile enrichment (both netkeiba-only).
  ``corner_backfill`` children stay SKIPPED (netkeiba-only; official results carry 通過順).

One day: the day's races from the DB (not netkeiba's listing); 0 → SKIPPED ``no_races_in_db``.
"""

from __future__ import annotations

import datetime

from horseracing_db.enums import EntryStatus, JobStatus
from horseracing_db.models import IngestionJob, OfficialWinPayout, Race, RaceHorse
from horseracing_scrape.jra.race_odds import refresh_race_win_odds
from horseracing_scrape.jra.race_refresh import refresh_race_changes, refresh_race_results
from sqlalchemy import func, select
from sqlalchemy.orm import Session

#: results are looked for from this long after the scheduled post time
RESULTS_AFTER = datetime.timedelta(minutes=10)


def entries_ready(session: Session, race_id: str) -> bool:
    """The race row exists with at least one started horse."""
    n = session.scalar(
        select(func.count())
        .select_from(RaceHorse)
        .where(RaceHorse.race_id == race_id, RaceHorse.entry_status == EntryStatus.STARTED)
    )
    return bool(n)


def results_due(race: Race, now: datetime.datetime) -> bool:
    if race.post_time is not None:
        return now >= race.post_time + RESULTS_AFTER
    jst = datetime.timezone(datetime.timedelta(hours=9))
    return now.astimezone(jst).date() > race.race_date


def _payouts_missing(session: Session, race_id: str) -> bool:
    n = session.scalar(
        select(func.count()).select_from(OfficialWinPayout).where(
            OfficialWinPayout.race_id == race_id
        )
    )
    return not n


def _call(s) -> dict:
    return {"job_type": s.job_type, "status": s.status, "written": s.written,
            "skipped": s.skipped, "errors": s.errors}


def run_one_official(
    session: Session, job: IngestionJob, *, refresh_origin: str, jra_fetcher
) -> IngestionJob:
    from . import runner as R

    race_id = job.scope_value or ""
    now = R._now()
    summary: dict = {"kind": "official", "route": "official", "refresh_origin": refresh_origin,
                     "skipped_netkeiba_only": ["exotic_quotes", "profiles"]}

    def finish(status: str, *, calls=(), error: str | None = None, **extra) -> IngestionJob:
        job.status = status
        job.completed_at = R._now()
        job.error_message = error
        job.processed_rows = sum(c.processed for c in calls)
        job.skipped_rows = sum(c.skipped for c in calls)
        job.error_count = sum(c.errors for c in calls)
        job.summary = {**summary, "written": sum(c.written for c in calls),
                       "calls": [_call(c) for c in calls], **extra}
        session.add(job)
        session.commit()
        return job

    if jra_fetcher is None:
        return finish(JobStatus.FAILED, error="official route unavailable (JRA interval / limiter)",
                      reason="jra_unavailable")
    race = session.get(Race, race_id)
    if race is None or not entries_ready(session, race_id):
        return finish(JobStatus.FAILED, error=f"{race_id}: no entry rows (run jrdb entries first)",
                      reason="no_entries")

    calls = []
    if results_due(race, now):
        if R.is_result_pending(session, race_id) or _payouts_missing(session, race_id):
            res, pay = refresh_race_results(session, race_id, fetcher=jra_fetcher,
                                            race_date=race.race_date)
            calls += [res] + ([pay] if pay is not None else [])
            published = res.extra.get("race_published") == 1
        else:
            published = True  # result and payouts already in: nothing to fetch
        status = (JobStatus.FAILED if any(c.status == JobStatus.FAILED for c in calls)
                  else JobStatus.PARTIAL if any(c.errors for c in calls) or not published
                  else JobStatus.SUCCEEDED)
        return finish(status, calls=calls, phase="results",
                      result_published=published,
                      result_pending=R.is_result_pending(session, race_id))

    changes = refresh_race_changes(session, race_id, fetcher=jra_fetcher,
                                   race_date=race.race_date)
    calls.append(changes)
    odds = refresh_race_win_odds(session, race_id, fetcher=jra_fetcher, race_date=race.race_date)
    calls.append(odds)
    changes_ok = changes.extra.get("changes_page_ok") == 1
    odds_adopted = odds.extra.get("odds_written_races", 0) > 0
    extra: dict = {"phase": "pre_race", "changes_page_ok": changes_ok,
                   "odds_written_by": "jra_official" if odds_adopted else None}
    pending = R.is_result_pending(session, race_id)
    if (R.CONFIG.predict_on_refresh and changes_ok and pending
            and entries_ready(session, race_id)):
        pid = R.enqueue_forecast_refresh(
            session, race_id, now=R._now(),
            origin="manual_ui" if refresh_origin == "manual_ui" else "auto_after_refresh",
        )
        if pid is not None:
            extra["predict_job_id"] = pid
    if odds_adopted:
        er = R._maybe_enqueue_expected_return(session, race_id, odds=odds,
                                              refresh_origin=refresh_origin)
        if er is not None:
            extra["expected_return_job_id"] = er
    if changes.status == JobStatus.FAILED:
        status = JobStatus.FAILED  # the day's changes are this route's load-bearing step
    elif any(c.status in (JobStatus.FAILED, JobStatus.PARTIAL) for c in calls) or not odds_adopted:
        status = JobStatus.PARTIAL
    else:
        status = JobStatus.SUCCEEDED
    return finish(status, calls=calls, **extra)


def run_day_official(session: Session, job: IngestionJob) -> IngestionJob:
    from . import runner as R
    from .enqueue import enqueue_race

    date = datetime.date.fromisoformat(job.scope_value or "")
    force = bool((job.summary or {}).get("force"))
    race_ids = list(session.scalars(
        select(Race.race_id).where(Race.race_date == date).order_by(Race.race_id)
    ))
    job.completed_at = R._now()
    if not race_ids:
        job.status = JobStatus.SKIPPED
        job.summary = {"kind": "discover", "route": "official", "races": 0,
                       "reason": "no_races_in_db", "force": force}
        session.add(job)
        session.commit()
        return job
    n_new = 0
    for rid in race_ids:
        _child, reused = enqueue_race(session, rid, origin="daily_bulk", trace_id=job.trace_id,
                                      force=force)
        if not reused:
            n_new += 1
    job.status = JobStatus.SUCCEEDED
    job.processed_rows = len(race_ids)
    job.summary = {"kind": "discover", "route": "official", "races": len(race_ids),
                   "children_new": n_new, "force": force, "corner_backfill": 0,
                   "race_ids": race_ids}
    session.add(job)
    session.commit()
    return job


__all__ = ["entries_ready", "results_due", "run_day_official", "run_one_official"]
