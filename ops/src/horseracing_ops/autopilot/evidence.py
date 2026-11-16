"""The DB evidence each stage is judged on (data-model.md「DB から読む証跡」). SELECT only; the
caller runs it inside a READ ONLY transaction (tests prove no write can slip through).

Persons readiness and the races a file version carries come from the saved JRDB texts on disk
(``persons_readiness`` / ``file_races`` of the JRDB CLI, called in-process — no request)."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path

from horseracing_db.models import IngestionJob, Race
from horseracing_db.models.jrdb import JrdbFile
from horseracing_scrape.corners import corners_complete_many
from horseracing_scrape.jrdb import files as jfiles
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from .. import JOB_TYPE_RACE

ACTIVE_FILE_STATES = ("applied", "partially_applied")


@dataclass(frozen=True)
class FileVersion:
    file_id: str
    kind: str
    variant: str
    status: str
    race_status: dict
    fetched_at: datetime.datetime | None
    published_at: datetime.datetime | None
    edition: str | None  # SED/SEC/SRB: sokuho | formal (by fetch time); None otherwise

    def applied_races(self) -> frozenset[str]:
        return frozenset(r for r, v in self.race_status.items() if v.get("status") == "applied")

    def races_with(self, status: str) -> frozenset[str]:
        return frozenset(r for r, v in self.race_status.items() if v.get("status") == status)


@dataclass(frozen=True)
class JobInfo:
    job_id: str
    status: str
    started_at: datetime.datetime | None
    completed_at: datetime.datetime | None
    created_at: datetime.datetime | None
    summary: dict
    trace_id: str | None


@dataclass
class DayEvidence:
    day: datetime.date
    races: dict[str, datetime.datetime | None] = field(default_factory=dict)  # race_id → post
    files: dict[str, list[FileVersion]] = field(default_factory=dict)  # kind → versions
    race_static_jrdb: frozenset[str] = frozenset()
    results_rows: frozenset[str] = frozenset()
    corners_ok: frozenset[str] = frozenset()
    results_source: dict[str, str] = field(default_factory=dict)
    refresh_jobs: dict[str, list[JobInfo]] = field(default_factory=dict)
    jra_results_running: bool = False
    persons_ready: bool | None = None  # None: no KYI text yet
    persons_unreviewed: int = 0
    file_races: dict[str, frozenset[str]] = field(default_factory=dict)  # file_id → race ids

    def versions(self, kind: str, *, edition: str | None = None) -> list[FileVersion]:
        out = [v for v in self.files.get(kind, []) if v.status not in ("superseded", "rejected")]
        if edition is not None:
            out = [v for v in out if v.edition == edition]
        return out

    def current(self, kind: str, *, edition: str | None = None) -> FileVersion | None:
        act = [v for v in self.versions(kind, edition=edition) if v.status in ACTIVE_FILE_STATES]
        return act[-1] if act else None

    def has_status(self, kinds: tuple[str, ...], status: str) -> bool:
        return any(v.status == status for k in kinds for v in self.files.get(k, []))


def _versions(session: Session, day: datetime.date) -> dict[str, list[FileVersion]]:
    out: dict[str, list[FileVersion]] = {}
    rows = session.scalars(
        select(JrdbFile).where(JrdbFile.data_date == day).order_by(JrdbFile.fetched_at)
    ).all()
    for r in rows:
        edition = (
            jfiles.sed_edition(r.data_date, r.fetched_at)
            if r.kind in jfiles.EDITION_KINDS and r.fetched_at is not None
            else None
        )
        out.setdefault(r.kind, []).append(
            FileVersion(
                str(r.jrdb_file_id),
                r.kind,
                r.variant,
                r.status,
                dict(r.race_status or {}),
                r.fetched_at,
                r.published_at,
                edition,
            )
        )
    return out


def _race_ids_of(session: Session, day: datetime.date) -> dict[str, datetime.datetime | None]:
    return {
        rid: post
        for rid, post in session.execute(
            select(Race.race_id, Race.post_time).where(Race.race_date == day)
        )
    }


def _provenance(session: Session, rids: list[str], group: str) -> dict[str, str]:
    if not rids:
        return {}
    rows = session.execute(
        text(
            "SELECT race_id, source FROM race_field_provenance "
            "WHERE field_group = :g AND race_id = ANY(:r)"
        ),
        {"g": group, "r": rids},
    )
    return {rid: src for rid, src in rows}


def _results_rows(session: Session, rids: list[str]) -> frozenset[str]:
    if not rids:
        return frozenset()
    rows = session.execute(
        text("SELECT DISTINCT race_id FROM race_results WHERE race_id = ANY(:r)"), {"r": rids}
    ).scalars()
    return frozenset(rows)


def _refresh_jobs(session: Session, rids: list[str]) -> dict[str, list[JobInfo]]:
    out: dict[str, list[JobInfo]] = {}
    if not rids:
        return out
    rows = session.scalars(
        select(IngestionJob)
        .where(IngestionJob.job_type == JOB_TYPE_RACE, IngestionJob.scope_value.in_(rids))
        .order_by(IngestionJob.created_at)
    ).all()
    for j in rows:
        out.setdefault(j.scope_value, []).append(
            JobInfo(
                str(j.ingestion_job_id),
                j.status,
                j.started_at,
                j.completed_at,
                j.created_at,
                dict(j.summary or {}),
                j.trace_id,
            )
        )
    return out


def _jra_results_running(session: Session, day: datetime.date, rids: list[str]) -> bool:
    scopes = [day.isoformat(), *rids]
    n = session.scalar(
        select(IngestionJob.ingestion_job_id)
        .where(
            IngestionJob.job_type == "jra_results",
            IngestionJob.status.in_(("running", "queued")),
            IngestionJob.scope_value.in_(scopes),
        )
        .limit(1)
    )
    return n is not None


def read_day(session: Session, day: datetime.date, *, artifacts: Path) -> DayEvidence:
    """Everything the seven stages read for one day (one READ ONLY transaction)."""

    from horseracing_scrape.jrdb.cli_write import file_races, persons_readiness

    races = _race_ids_of(session, day)
    rids = sorted(races)
    ev = DayEvidence(day=day, races=races)
    ev.files = _versions(session, day)
    ev.race_static_jrdb = frozenset(
        r for r, s in _provenance(session, rids, "race_static").items() if s == "jrdb"
    )
    ev.results_rows = _results_rows(session, rids)
    ev.corners_ok = frozenset(r for r, ok in corners_complete_many(session, rids).items() if ok)
    ev.results_source = _provenance(session, rids, "results")
    ev.refresh_jobs = _refresh_jobs(session, rids)
    ev.jra_results_running = _jra_results_running(session, day, rids)
    persons = persons_readiness(session, artifacts, day) if ev.files.get("KYI") else None
    if persons is not None:
        ev.persons_ready = bool(persons["ready"])
        ev.persons_unreviewed = len(persons["jockey"]["unreviewed"]) + len(
            persons["trainer"]["unreviewed"]
        )
    if ev.files.get("HJC"):
        ev.file_races = {
            v["jrdb_file_id"]: frozenset(v["races"])
            for v in file_races(session, artifacts, "HJC", day)
        }
    return ev


def masters_present(session: Session, file_day: datetime.date) -> dict[str, bool]:
    kinds = set(
        session.scalars(
            select(JrdbFile.kind).where(
                JrdbFile.data_date == file_day, JrdbFile.kind.in_(("KZA", "CZA"))
            )
        )
    )
    return {"KZA": "KZA" in kinds, "CZA": "CZA" in kinds}


def race_days(session: Session, start: datetime.date, end: datetime.date) -> set[datetime.date]:
    return set(
        session.scalars(
            select(Race.race_date).where(Race.race_date.between(start, end)).distinct()
        )
    )


def jrdb_days(session: Session, start: datetime.date, end: datetime.date) -> set[datetime.date]:
    return set(
        session.scalars(
            select(JrdbFile.data_date)
            .where(JrdbFile.data_date.between(start, end), JrdbFile.kind.in_(("BAC", "KYI")))
            .distinct()
        )
    )


__all__ = [
    "DayEvidence",
    "jrdb_days",
    "FileVersion",
    "JobInfo",
    "masters_present",
    "race_days",
    "read_day",
]
