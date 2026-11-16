"""Builders for the autopilot unit tests (Feature 180): JST times, evidence, calendar, context."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot import JST, STAGES
from horseracing_ops.autopilot.calendar import DayCalendar
from horseracing_ops.autopilot.evidence import DayEvidence, FileVersion, JobInfo
from horseracing_ops.autopilot.policy import AutopilotPolicy
from horseracing_ops.autopilot.stages import Ctx

SAT = datetime.date(2026, 11, 21)
SUN = datetime.date(2026, 11, 22)


def t(day: datetime.date, hh: int, mm: int = 0, *, plus: int = 0) -> datetime.datetime:
    return datetime.datetime.combine(
        day + datetime.timedelta(days=plus), datetime.time(hh, mm), tzinfo=JST
    )


def rid(day: datetime.date, venue: str, no: int) -> str:
    return f"{day.year}{venue}0501{no:02d}"


def races(day: datetime.date, n: int = 2, *, first_post=(10, 0), venue="05") -> dict:
    out = {}
    for i in range(n):
        hh, mm = first_post
        post = t(day, hh, mm) + datetime.timedelta(minutes=30 * i)
        out[rid(day, venue, i + 1)] = post
    return out


def policy(*, mode="live", netkeiba=True, paused=False, enabled=True, **stages) -> AutopilotPolicy:
    st = {s: True for s in STAGES}
    st.update(stages)
    return AutopilotPolicy(enabled=enabled, mode=mode, stages=st, collection_paused=paused,
                           netkeiba_enabled=netkeiba)


def ctx(now, *, pol=None, attempts=None, enqueued=None, fingerprint=None) -> Ctx:
    return Ctx(now=now, policy=pol or policy(), attempts=attempts or {},
               enqueued=enqueued or {}, fingerprint=fingerprint or [["p", 1]])


_n = 0


def fv(kind, status, *, applied=(), pending=(), edition=None, fetched_at=None) -> FileVersion:
    global _n
    _n += 1
    rs = {r: {"status": "applied"} for r in applied}
    rs.update({r: {"status": "pending", "reason": "awaiting_official_results"} for r in pending})
    return FileVersion(f"f{_n}", kind, "daily", status, rs, fetched_at, None, edition)


def job(status="succeeded", *, started=None, odds=True, predict=True) -> JobInfo:
    summary = {}
    if odds:
        summary["odds_written_by"] = "jra_official"
    if predict:
        summary["predict_job_id"] = "p1"
    return JobInfo("j", status, started, started, started, summary, None)


def ev(day, race_map=None, **kw) -> DayEvidence:
    e = DayEvidence(day=day, races=race_map if race_map is not None else races(day))
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def dc(day, expected=None, *, kind="open", reason=None, source="calendar") -> DayCalendar:
    return DayCalendar(day, kind, frozenset(expected) if expected is not None else None,
                       source if expected is not None else None,
                       reason if expected is None else None)
