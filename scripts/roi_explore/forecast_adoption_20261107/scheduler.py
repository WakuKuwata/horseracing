"""Fixed local refresh requests and read-only observations without interim scoring."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import http.client
import json
import os
from pathlib import Path
import stat
import uuid

from . import contract as C

# Attempt each morning/recovery bucket at most once.
BUCKETS = ((8, 0), (8, 30), (9, 0), (9, 30), (12, 0))
ENVIRONMENT = C.ROOT / "config/.env.forecast-adoption-20261107"


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def action(reg, instant):
    local = instant.astimezone(C.JST)
    start, end = (dt.date.fromisoformat(reg["window"][k]) for k in ("from", "to"))
    if local.date() < start:
        return "WAITING_FOR_WINDOW", None
    minute = local.hour * 60 + local.minute
    if local.date() > end:
        if local.date() <= end + dt.timedelta(days=7) and 420 <= minute < 445:
            return "PREPARE_FINAL", f"{local:%Y%m%d}-0700"
        return "FINAL_CHECK", None
    if 420 <= minute < 445:
        return "PREPARE", f"{local:%Y%m%d}-0700"
    for hour, offset in BUCKETS:
        if hour * 60 + offset <= minute < hour * 60 + offset + 25:
            return "CAPTURE", f"{local:%Y%m%d}-{hour:02d}{offset:02d}"
    return "WAITING_FOR_CAPTURE_TIME", None


def _environment(path):
    details = path.lstat()
    if (
        path.is_symlink()
        or not stat.S_ISREG(details.st_mode)
        or stat.S_IMODE(details.st_mode) != 0o600
        or details.st_uid != os.geteuid()
        or path.resolve() != path.absolute()
    ):
        raise ValueError(
            "observer_environment_requires_owned_regular_0600_file_without_symlinks"
        )
    values = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def database_url():
    """Read only the trial's dedicated observer profile; never fall back to owner roles."""
    values = _environment(ENVIRONMENT)
    value = values.get("DATABASE_URL")
    if not value:
        raise ValueError("observer_database_not_configured")
    from sqlalchemy.engine import make_url

    url = make_url(value)
    if (
        url.username != "hr_forecast_observer_20261107"
        or url.host != "127.0.0.1"
        or url.port != 15432
        or url.database != "horseracing"
        or not url.password
        or url.get_backend_name() != "postgresql"
        or url.query
    ):
        raise ValueError("dedicated_forecast_observer_local_endpoint_required")
    return url.render_as_string(hide_password=False)


def refresh_days(reg, instant):
    today = instant.astimezone(C.JST).date()
    start, end = (dt.date.fromisoformat(reg["window"][key]) for key in ("from", "to"))
    if today > end:
        return [str(end)] if today <= end + dt.timedelta(days=7) else []
    return [
        str(day) for day in (today, today - dt.timedelta(days=1)) if start <= day <= end
    ]


def request_refresh(day):
    """Enqueue the existing worker through a fixed loopback endpoint; never follow redirects."""
    day = dt.date.fromisoformat(day).isoformat()
    connection = http.client.HTTPConnection("127.0.0.1", 8001, timeout=15)
    try:
        connection.request(
            "POST",
            f"/ops/v1/days/{day}/refresh",
            body=b'{"force":false}',
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        response = connection.getresponse()
        body = response.read(65537)
        if response.status != 202 or len(body) > 65536:
            raise ValueError("local_refresh_response_rejected")
        if (
            response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            != "application/json"
        ):
            raise ValueError("local_refresh_response_not_json")
        payload = json.loads(body)
        trace = str(uuid.UUID(payload["trace_id"]))
        if (
            payload.get("scope") != "day"
            or payload.get("scope_value") != day
            or payload.get("status")
            not in ("queued", "running", "succeeded", "partial", "failed", "skipped")
            or payload.get("children") != []
            or payload.get("poll_url") != f"/ops/v1/batches/{trace}"
        ):
            raise ValueError("local_refresh_response_schema_rejected")
        return {
            "day": day,
            "trace_id": trace,
            "status": payload["status"],
            "force": False,
        }
    finally:
        connection.close()


def prepare_bucket(study, path, reg, bucket, instant):
    attempt = study / "preparation-attempts" / f"{bucket}.json"
    if attempt.exists():
        return {
            "status": "PREPARATION_BUCKET_ALREADY_ATTEMPTED",
            "bucket": bucket,
            "target_result_values_read": False,
            "requires_attention": not (
                study / "preparation-receipts" / f"{bucket}.json"
            ).exists(),
        }
    days = refresh_days(reg, instant)
    C.publish(
        attempt,
        {
            "status": "ATTEMPT_STARTED",
            "bucket": bucket,
            "registration_sha256": C.sha(path),
            "days": days,
            "force": False,
            "retry_if_response_unknown": False,
            "target_result_values_read": False,
        },
    )
    responses = [request_refresh(day) for day in days]
    C.publish(
        study / "preparation-receipts" / f"{bucket}.json",
        {"bucket": bucket, "responses": responses},
    )
    return {
        "status": "PREPARATION_REQUESTED",
        "bucket": bucket,
        "responses": responses,
        "target_result_values_read": False,
        "requires_attention": any(
            row["status"] in ("failed", "partial") for row in responses
        ),
    }


def _status(study, result):
    from small_gain_budget import _atomic_write

    result = {
        **result,
        "checked_at": utc_now().isoformat(),
        "automatic_promotion": False,
        "requires_attention": result.get("requires_attention", False),
    }
    _atomic_write(
        study / "scheduler-status.json", (json.dumps(result, indent=2) + "\n").encode()
    )
    return result


def run_once(registration_path=C.REGISTRATION):
    path = Path(registration_path).resolve()
    study = path.parent
    study.mkdir(parents=True, exist_ok=True)
    final_attempted = False
    with (study / ".scheduler.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {
                "status": "ANOTHER_OBSERVATION_RUNNING",
                "automatic_promotion": False,
            }
        try:
            if (study / "dependency-stop.json").exists():
                return _status(
                    study,
                    {
                        "status": "STOPPED_FROZEN_IDENTITY_CHANGED",
                        "target_result_values_read": False,
                        "requires_attention": True,
                    },
                )
            reg = C.load_registration(path)
            instant = utc_now()
            state, bucket = action(reg, instant)
            if state in ("WAITING_FOR_WINDOW", "WAITING_FOR_CAPTURE_TIME"):
                return _status(
                    study,
                    {
                        "status": state,
                        "window": reg["window"],
                        "target_result_values_read": False,
                    },
                )
            if (study / "active-control-stop.json").exists():
                return _status(
                    study,
                    {
                        "status": "STOPPED_ACTIVE_CONTROL_CHANGED",
                        "target_result_values_read": False,
                        "requires_attention": True,
                    },
                )
            final_exists = C.resolve(reg["final_receipt"]).exists()
            preparation = None
            if state in ("PREPARE", "PREPARE_FINAL") and not final_exists:
                preparation = prepare_bucket(study, path, reg, bucket, instant)
                if state == "PREPARE":
                    return _status(study, preparation)
            if state in ("FINAL_CHECK", "PREPARE_FINAL") or final_exists:
                from .evaluate import evaluate

                final_attempted = True
                answer = evaluate(
                    path,
                    C.resolve(reg["records_root"]),
                    C.resolve(reg["final_receipt"]),
                    database_url=None if final_exists else database_url(),
                )
                return _status(
                    study,
                    {
                        "status": answer.get("status", "FINAL_CHECK_COMPLETE"),
                        "decision_path": reg["final_receipt"],
                        "preparation": preparation,
                        "target_result_values_read": answer.get(
                            "labels_read",
                            True if answer.get("statistics") is not None else None,
                        ),
                        "requires_attention": answer.get("requires_attention", False)
                        or bool(preparation and preparation.get("requires_attention"))
                        or "REVIEW_REQUIRED" in answer.get("status", "")
                        or answer.get("status", "").startswith("STOPPED")
                        or answer.get("status")
                        in ("INSUFFICIENT_COVERAGE", "CONFIRMATION_NOT_PROVEN"),
                    },
                )
            attempted = study / "attempts" / f"{bucket}.json"
            if attempted.exists():
                return _status(
                    study,
                    {
                        "status": "CAPTURE_BUCKET_ALREADY_ATTEMPTED",
                        "bucket": bucket,
                        "target_result_values_read": False,
                    },
                )
            C.publish(
                attempted,
                {
                    "status": "ATTEMPT_STARTED",
                    "bucket": bucket,
                    "registration_sha256": C.sha(path),
                    "target_result_values_read": False,
                },
            )
            previous = os.environ.get("DATABASE_URL")
            try:
                os.environ["DATABASE_URL"] = database_url()
                from .capture import capture

                output = C.resolve(reg["records_root"]) / bucket
                answer = capture(path, output)
            finally:
                if previous is None:
                    os.environ.pop("DATABASE_URL", None)
                else:
                    os.environ["DATABASE_URL"] = previous
            # Capture owns the evidence; this status contains no outcome scores.
            return _status(
                study,
                {
                    "status": "CAPTURE_FINISHED",
                    "bucket": bucket,
                    "output": str(output.relative_to(C.ROOT)),
                    "capture_status": answer.get("status")
                    if isinstance(answer, dict)
                    else None,
                    "target_result_values_read": False,
                    "requires_attention": not isinstance(answer, dict)
                    or answer.get("status") != "CAPTURED",
                },
            )
        except Exception as exc:
            # SQLAlchemy exception messages may contain credentials.
            if (
                isinstance(exc, ValueError)
                and str(exc).startswith(
                    ("frozen_", "registered_configuration_", "reservation_manifest_")
                )
                and not (study / "dependency-stop.json").exists()
            ):
                C.publish(
                    study / "dependency-stop.json",
                    {
                        "status": "STOPPED_FROZEN_IDENTITY_CHANGED",
                        "at": dt.datetime.now(dt.timezone.utc),
                        "target_result_values_read": None if final_attempted else False,
                    },
                )
            return _status(
                study,
                {
                    "status": "OBSERVATION_STOPPED_ERROR",
                    "error_type": type(exc).__name__,
                    "target_result_values_read": None if final_attempted else False,
                    "requires_attention": True,
                },
            )


def launch_agent_document():
    return {
        "Label": "jp.horseracing.forecast-adoption-20261107",
        "ProgramArguments": [
            str(C.ROOT / "training/.venv/bin/python"),
            "-m",
            "scripts.roi_explore.forecast_adoption_20261107.scheduler",
        ],
        "WorkingDirectory": str(C.STUDY / "runtime"),
        "StartInterval": 900,
        "RunAtLoad": True,
        "EnvironmentVariables": {
            **{
                key: "1"
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
            "HORSERACING_FORECAST_WORKSPACE": str(C.ROOT),
        },
        "StandardOutPath": str(C.STUDY / "scheduler.stdout.log"),
        "StandardErrorPath": str(C.STUDY / "scheduler.stderr.log"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, default=C.REGISTRATION)
    args = parser.parse_args()
    print(json.dumps(run_once(args.registration), ensure_ascii=False))
