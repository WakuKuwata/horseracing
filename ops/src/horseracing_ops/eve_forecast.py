"""Queue and dispatch previous-day previews without importing the model stack."""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import uuid

from horseracing_db.enums import JobStatus, Source
from horseracing_db.models import IngestionJob, Race
from sqlalchemy import select, text

from .source_exclusive180 import (
    POLICY_ENV,
    ROOT,
    SERVICE_TIMEOUT_SECONDS,
    VERSION,
    DispatchRefused,
    _complete,
    _json_file,
    _runtime_paths,
    require,
    source_mode,
)

JOB_TYPE_EVE_FORECAST = "eve_forecast"
JST = dt.timezone(dt.timedelta(hours=9))
_REASON = re.compile(r"[A-Z][A-Z0-9_]{1,100}")


def is_eve(day, *, now=None):
    now = now or dt.datetime.now(JST)
    return day == now.astimezone(JST).date() + dt.timedelta(days=1)


def enqueue_eve_forecast(session, race_id):
    session.execute(
        text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"eve-forecast:{race_id}"}
    )
    active = session.scalars(
        select(IngestionJob)
        .where(IngestionJob.job_type == JOB_TYPE_EVE_FORECAST)
        .where(IngestionJob.scope_value == race_id)
        .where(IngestionJob.status.in_((JobStatus.QUEUED, JobStatus.RUNNING)))
        .order_by(IngestionJob.created_at.desc())
    ).first()
    if active is not None:
        return active, True
    job = IngestionJob(
        source=Source.JRDB,
        job_type=JOB_TYPE_EVE_FORECAST,
        scope="race",
        scope_value=race_id,
        status=JobStatus.QUEUED,
        max_retry=0,
    )
    session.add(job)
    session.flush()
    return job, False


def run_eve_forecast(session, job, *, launch=subprocess.run):
    try:
        mode, policy, policy_sha = source_mode()
        require(mode == "exclusive", "EVE_SOURCE_MODE_REQUIRED", not_ready=True)
        race_id = job.scope_value
        require(
            isinstance(race_id, str) and re.fullmatch(r"[0-9]{12}", race_id),
            "EVE_RACE_ID_INVALID",
            not_ready=True,
        )
        race = session.get(Race, race_id)
        require(race is not None and is_eve(race.race_date), "EVE_DATE_REQUIRED", not_ready=True)
        day = race.race_date
        profile, model_config, _ = _runtime_paths(os.environ)
        out = (
            ROOT
            / "artifacts/source-exclusive180/ops"
            / str(job.ingestion_job_id)
            / uuid.uuid4().hex
        )
        require(not any(p.is_symlink() for p in (out, *out.parents)), "EVE_OUTPUT_PATH_INVALID")
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"DATABASE_URL", "DATABASE_URL_OWNER", "VIRTUAL_ENV"}
        }
        env[POLICY_ENV] = str(policy)
        env["HORSERACING_SOURCE_CONTRACT"] = VERSION
        command = [
            str(ROOT / "live/.venv/bin/python"),
            "-m",
            "scripts.source_exclusive180.eve_service",
            "--race-id",
            race_id,
            "--date",
            day.isoformat(),
            "--database-profile",
            str(profile),
            "--policy",
            str(policy),
            "--model-config",
            str(model_config),
            "--out",
            str(out),
        ]
        execution = launch(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=SERVICE_TIMEOUT_SECONDS,
            check=False,
            start_new_session=True,
        )
        evidence = out / "result.json"
        result = _json_file(evidence, reason="EVE_SERVICE_RESULT_UNAVAILABLE")
        require(
            result.get("race_id") == race_id
            and result.get("race_date") == day.isoformat()
            and source_mode() == (mode, policy, policy_sha),
            "EVE_SERVICE_SCOPE_INVALID",
        )
        if result.get("status") == "ready" and execution.returncode == 0:
            return _complete(
                session,
                job,
                status=JobStatus.SUCCEEDED,
                native_status="EVE_READY",
                details={"kind": "eve_forecast", "eve_result_path": str(evidence)},
            )
        reason = result.get("reason", "")
        require(isinstance(reason, str) and _REASON.fullmatch(reason), "EVE_SERVICE_REASON_INVALID")
        return _complete(
            session,
            job,
            status=JobStatus.SKIPPED,
            native_status="EVE_NOT_READY",
            reason=reason,
            details={"eve_result_path": str(evidence)},
        )
    except DispatchRefused as error:
        return _complete(
            session,
            job,
            status=JobStatus.SKIPPED if error.not_ready else JobStatus.FAILED,
            native_status="EVE_NOT_READY",
            reason=error.reason,
        )
    except subprocess.TimeoutExpired:
        return _complete(
            session,
            job,
            status=JobStatus.FAILED,
            native_status="EVE_NOT_READY",
            reason="EVE_SERVICE_TIMEOUT",
        )
