"""Manual future KYI/CYB capture; two known daily endpoints, never an availability claim."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import fcntl
import logging
import os
from pathlib import Path
import stat
from types import SimpleNamespace

from dotenv import dotenv_values
import httpx

from horseracing_scrape.jrdb.fetch import (
    INTERVAL_ENV,
    PASSWORD_ENV,
    TIMEOUT_S,
    USER_AGENT,
    USER_ENV,
    JrdbFetcher,
    url_single,
)
from horseracing_scrape.jrdb.policy import read_policy, validate_startup
from horseracing_scrape.jrdb.request_gate import RequestGate
from horseracing_scrape.jrdb.research179.collector import collect
from horseracing_training.jrdb_feature_cycle179 import cli as core
from horseracing_training.jrdb_feature_cycle179.records import (
    aware_utc,
    identity_sha,
    sha256_bytes,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from .common import ART, ROOT, require

JST = dt.timezone(dt.timedelta(hours=9))
KINDS = ("KYI", "CYB")
RUNTIME_VERIFIER = None


def _runtime(path):
    require(path is not None, "RUNTIME_REGISTRATION_REQUIRED")
    path = Path(path)
    require(path.is_absolute() and path.is_file(), "RUNTIME_REGISTRATION_REQUIRED")
    if RUNTIME_VERIFIER is None:
        from .runtime import verify_runtime

        runtime = verify_runtime(path)
    else:
        runtime = RUNTIME_VERIFIER(path)
    require(
        runtime["year"] == 2026
        and runtime["groups"] == ["T2", "M1"]
        and runtime["recipe"] == "union-T2-M1",
        "RUNTIME_SCOPE_MISMATCH",
    )
    return runtime["operational_registration_sha"], sha256_bytes(path.read_bytes())


def _window(day, now):
    now = aware_utc(now).astimezone(JST)
    lo = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(19), JST)
    hi = dt.datetime.combine(day, dt.time(9), JST)
    require(lo <= now <= hi, "OUTSIDE_CAPTURE_WINDOW")


def _rollout(store):
    rollout = store.read_json("operations/rollout.json")
    require(
        rollout.get("status") == "VERIFIED"
        and rollout.get("owner_root") == str(ROOT)
        and rollout.get("old_ungated_processes") == 0
        and rollout.get("request_gate_sha")
        == sha256_bytes(
            (ROOT / "scrape/src/horseracing_scrape/jrdb/request_gate.py").read_bytes()
        )
        and rollout.get("fetch_sha")
        == sha256_bytes(
            (ROOT / "scrape/src/horseracing_scrape/jrdb/fetch.py").read_bytes()
        ),
        "ROLLOUT_NOT_VERIFIED",
    )


def _guard(day, registration_path, policy_path, store, clock):
    require(day.year == 2026, "UNREGISTERED_CAPTURE_YEAR")
    runtime_sha = _runtime(registration_path)
    doc = read_policy(policy_path)
    require(
        day.isoformat() in doc.get("capture_only_dates", [])
        and bool(doc.get("capture_only_approved_by"))
        and bool(doc.get("capture_only_approved_at")),
        "DAY_NOT_APPROVED",
    )
    require(doc.get("jrdb_enabled") is True, "JRDB_DISABLED")
    _window(day, clock())
    _rollout(store)
    return runtime_sha


def _credentials(policy_path, clock):
    path = ROOT / "config/.env.jrdb"
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_uid == os.geteuid()
        and not path.is_symlink(),
        "PRIVATE_JRDB_CREDENTIAL_PROFILE_REQUIRED",
    )
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r") as stream:
        opened = os.fstat(stream.fileno())
        require(
            (opened.st_dev, opened.st_ino) == (info.st_dev, info.st_ino),
            "JRDB_CREDENTIAL_PROFILE_CHANGED",
        )
        values = dotenv_values(stream=stream)
    env = dict(os.environ)
    for name in (USER_ENV, PASSWORD_ENV):
        require(bool(values.get(name)), "JRDB_CREDENTIALS_REQUIRED")
        env[name] = values[name]
    # Never weaken an inherited/policy interval. The prospective sidecar also keeps a 5s floor.
    env.setdefault(INTERVAL_ENV, "5")
    startup = validate_startup(
        policy_path=policy_path,
        env=env,
        needs_credentials=True,
        is_archive=False,
        now_jst=aware_utc(clock()).astimezone(JST),
    )
    require(startup.interval_s >= 5, "SHARED_FIVE_SECOND_INTERVAL_REQUIRED")
    return startup, env


@contextmanager
def _fetcher(startup, gate, clock, before_send):
    with httpx.Client(
        follow_redirects=False, timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT}
    ) as client:
        yield JrdbFetcher(
            credentials=startup.credentials,
            min_interval_s=startup.interval_s,
            client=client,
            clock=clock,
            before_send=before_send,
            request_gate=gate,
        )


@contextmanager
def _quiet_http_logs():
    """Do not let externally configured HTTP debug handlers print private endpoints."""
    names = {"httpx", "httpcore"} | {
        name
        for name in logging.root.manager.loggerDict
        if name.startswith(("httpx.", "httpcore."))
    }
    loggers = [
        (
            logging.getLogger(name),
            logging.getLogger(name).level,
            logging.getLogger(name).disabled,
        )
        for name in names
    ]
    try:
        for logger, _, _ in loggers:
            logger.setLevel(logging.CRITICAL + 1)
            logger.disabled = True
        yield
    finally:
        for logger, level, disabled in loggers:
            logger.setLevel(level)
            logger.disabled = disabled


def _plan(day):
    body = {
        "schema_version": "179-capture-v1",
        "from": day.isoformat(),
        "through": day.isoformat(),
        "kinds": list(KINDS),
        "targets": [
            {"kind": kind, "variant": "daily", "data_date": day.isoformat()}
            for kind in KINDS
        ],
        "existing": [],
        "unresolved": [],
        "max_requests": 2,
        "target_basis": "REGISTERED_PROSPECTIVE_KNOWN_DAILY_ENDPOINT_AVAILABILITY_NOT_YET_PROVEN",
        "listing_confirmed": False,
        "availability_proven": False,
        "endpoint_sha256": {
            kind: sha256_bytes(url_single(kind, day).encode()) for kind in KINDS
        },
        "archive_or_imported_material_permitted": False,
        "automatic_retries": 0,
    }
    return {"plan_sha256": identity_sha(body), **body}


def capture_day(
    day,
    *,
    output,
    send=False,
    clock=lambda: dt.datetime.now(dt.UTC),
    runtime_registration_path=None,
):
    """Create one private execution directory; send defaults to false.

    Real sends require a new runtime registration and consume one persistent slot
    per day/kind even on 404. Use a fresh output directory; no implicit retries.
    """
    day = dt.date.fromisoformat(day) if isinstance(day, str) else day
    require(
        isinstance(day, dt.date)
        and not isinstance(day, dt.datetime)
        and day.year == 2026,
        "UNREGISTERED_CAPTURE_YEAR",
    )
    require(type(send) is bool, "EXPLICIT_SEND_BOOLEAN_REQUIRED")
    store = ArtifactStore(ART, owner_root=ROOT)
    destination = store.path(output)
    require(
        not any(
            (destination / name).exists()
            for name in ("plan.json", "capture.json", "decode.json")
        ),
        "OUTPUT_ALREADY_USED",
    )
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination.chmod(0o700)
    plan = _plan(day)
    plan_path = store.write_json(destination / "plan.json", plan)
    catalog_path = store.write_json(
        destination / "catalog.json",
        {
            "codebooks": {"course_type": ["1", "2", "3"]},
            "unknown_codes": "NA",
            "indices": "POINT_IN_TIME_COMPONENT_AND_REVISION_PROOF_STILL_REQUIRED",
        },
    )
    capture_args = SimpleNamespace(plan=str(plan_path), dry_run=True)
    if not send:
        captured = core._capture(capture_args, store, ROOT, clock)
        store.write_json(destination / "capture.json", captured)
        store.write_json(
            destination / "decode.json",
            {"status": "NOT_RUN", "reason": "DRY_RUN_NO_MEMBERS", "rows": 0},
        )
        return {
            "status": "DRY_RUN",
            "requests_sent": 0,
            "output": str(destination),
            "availability_proven": False,
        }
    policy_path = ROOT / "config/source-operations.json"
    runtime_sha, runtime_file_sha = _guard(
        day, runtime_registration_path, policy_path, store, clock
    )
    day_control = store.path(f"forward-capture-control/{day.isoformat()}")
    day_control.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(
        day_control / "capture.lock",
        os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            not any((day_control / f"{kind}.json").exists() for kind in KINDS),
            "DAY_REQUEST_ALREADY_RESERVED",
        )
        startup, env = _credentials(policy_path, clock)
        gate = RequestGate(
            ROOT / "artifacts/jrdb/control",
            policy_path,
            owner_root=ROOT,
            clock=clock,
            env=env,
        )
        allowed = {url_single(kind, day): kind for kind in KINDS}

        def before_send(url):
            require(url in allowed, "UNREGISTERED_DAILY_ENDPOINT")
            require(
                _guard(day, runtime_registration_path, policy_path, store, clock)
                == (runtime_sha, runtime_file_sha),
                "RUNTIME_CHANGED_DURING_CAPTURE",
            )
            kind = allowed[url]
            slot = day_control / f"{kind}.json"
            require(not slot.exists(), "DAY_REQUEST_ALREADY_RESERVED")
            require(
                len(list(day_control.glob("KYI.json")))
                + len(list(day_control.glob("CYB.json")))
                < 2,
                "TWO_REQUEST_BUDGET_EXHAUSTED",
            )
            store.write_json(
                slot,
                {
                    "kind": kind,
                    "day": day.isoformat(),
                    "reserved_at": aware_utc(clock()),
                    "endpoint_sha256": plan["endpoint_sha256"][kind],
                    "runtime_registration_sha": runtime_sha,
                    "runtime_file_sha": runtime_file_sha,
                    "output": str(destination.relative_to(ART)),
                    "retry_permitted": False,
                },
            )

        with _quiet_http_logs(), _fetcher(startup, gate, clock, before_send) as fetcher:
            try:
                result = collect(plan, fetcher=fetcher, store=store, clock=clock)
                require(
                    fetcher.requests_sent <= 2 and result["requests_sent"] <= 2,
                    "TWO_REQUEST_BUDGET_EXHAUSTED",
                )
                captured = {
                    "status": "PARTIAL"
                    if result["errors"] or result["unresolved"]
                    else "COMPLETE",
                    **result,
                    "runtime_registration_sha": runtime_sha,
                    "runtime_file_sha": runtime_file_sha,
                    "actual_requests_sent": fetcher.requests_sent,
                }
            except Exception as exc:
                captured = {
                    "status": "REFUSED",
                    "reason": "REGISTERED_CAPTURE_REFUSED",
                    "error_type": type(exc).__name__,
                    "requests_sent": fetcher.requests_sent,
                    "runtime_registration_sha": runtime_sha,
                    "runtime_file_sha": runtime_file_sha,
                    "automatic_retries": 0,
                }
        captured_path = store.write_json(destination / "capture.json", captured)
        members = captured.get("member_receipts", [])
        if captured["status"] == "REFUSED" or not members:
            decoded = {
                "status": "NOT_RUN",
                "reason": "NO_COMPLETE_CAPTURED_INPUT",
                "rows": 0,
            }
        elif len({m["kind"] for m in members}) != len(members):
            decoded = {
                "status": "REFUSED",
                "reason": "AMBIGUOUS_DAILY_MEMBER",
                "rows": 0,
            }
        else:
            decoded = core._decode(
                SimpleNamespace(
                    receipt_manifest=str(captured_path), catalog=str(catalog_path)
                ),
                store,
                ROOT,
                clock,
            )
        store.write_json(destination / "decode.json", decoded)
        complete = (
            captured["status"] == "COMPLETE"
            and decoded["status"] == "COMPLETE"
            and {m["kind"] for m in members} == set(KINDS)
        )
        cutoff = dt.datetime.combine(day, dt.time(9), JST)
        overrun = aware_utc(clock()) > cutoff
        return {
            "status": "REFUSED"
            if captured["status"] == "REFUSED"
            else "LATE"
            if overrun
            else "COMPLETE"
            if complete
            else "PARTIAL",
            "requests_sent": captured["requests_sent"],
            "output": str(destination),
            "decode_status": decoded["status"],
            "processing_after_0900": overrun,
            "automatic_retries": 0,
            "supplier_availability_was_not_assumed": True,
            "new_fits": 0,
        }
    finally:
        os.close(fd)
