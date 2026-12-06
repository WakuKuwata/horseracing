"""Refresh-accept endpoints (Feature 024): enqueue and return 202 immediately (never block).

POST /races/{race_id}/refresh  — 1 race (US1)
POST /days/{date}/refresh      — all races on a date (US2)
"""

from __future__ import annotations

import datetime
import re

from horseracing_db.models import Race

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from .. import API_PREFIX
from ..deps import get_session
from ..enqueue import enqueue_day_parent, enqueue_race, race_exists
from ..eve_forecast import enqueue_eve_forecast, is_eve
from ..schemas import BatchAccepted, ErrorBody, JobAccepted, RefreshRequest

router = APIRouter(tags=["refresh"])

_RACE_ID = re.compile(r"^[0-9]{12}$")
_ERRORS = {404: {"model": ErrorBody}, 409: {"model": ErrorBody}, 422: {"model": ErrorBody}}


def _err(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"status": status, "code": code, "detail": detail})


def _job_poll(job_id) -> str:
    return f"{API_PREFIX}/jobs/{job_id}"


def _accepted(job, reused: bool) -> JobAccepted:
    return JobAccepted(job_id=job.ingestion_job_id, status=job.status, reused=reused,
                       scope_value=job.scope_value, poll_url=_job_poll(job.ingestion_job_id))


@router.post("/races/{race_id}/refresh", status_code=202, response_model=JobAccepted,
             responses=_ERRORS)
def refresh_race(race_id: str, body: RefreshRequest | None = None,
                 session: Session = Depends(get_session)):
    if not _RACE_ID.match(race_id):
        return _err(422, "invalid_race_id", "race_id must be 12 digits")
    if not race_exists(session, race_id):
        return _err(404, "race_not_found", f"race {race_id} not found")
    force = bool(body.force) if body else False
    job, reused = enqueue_race(session, race_id, origin="manual_ui", force=force)
    return _accepted(job, reused)


@router.post("/days/{date}/refresh", status_code=202, response_model=BatchAccepted,
             responses=_ERRORS)
def refresh_day(date: datetime.date, body: RefreshRequest | None = None,
                session: Session = Depends(get_session)):
    """Accept a day refresh and return 202 immediately. The worker discovers the day's races from
    netkeiba and fans out refresh_race children; poll the batch for progress. No netkeiba round-trip
    here (never block), and any date is accepted — discovery (not the DB) decides the race set."""
    force = bool(body.force) if body else False
    parent = enqueue_day_parent(session, date, force=force)
    return BatchAccepted(
        trace_id=parent.trace_id, status=parent.status,
        scope_value=parent.scope_value, poll_url=f"{API_PREFIX}/batches/{parent.trace_id}",
        children=[],  # discovered + enqueued by the worker; surfaced via the batch poll
    )


@router.post("/races/{race_id}/eve-forecast", status_code=202, response_model=JobAccepted,
             responses=_ERRORS)
def eve_forecast(race_id: str, session: Session = Depends(get_session)):
    if not _RACE_ID.fullmatch(race_id):
        return _err(422, "invalid_race_id", "race_id must be 12 digits")
    race = session.get(Race, race_id)
    if race is None:
        return _err(404, "race_not_found", f"race {race_id} not found")
    if not is_eve(race.race_date):
        return _err(409, "eve_date_required", "前日予測は開催日の前日に作成できます。")
    job, reused = enqueue_eve_forecast(session, race_id)
    return _accepted(job, reused)
