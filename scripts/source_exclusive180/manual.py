"""Manual JRDB/JRA-only operations; the default only publishes a zero-I/O plan.

This entry point delegates entries and refreshes to the native service. Operations
whose canonical writer is unavailable remain explicitly NOT_READY.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit

from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
)

from scripts.source_exclusive180.serving_policy import validate_serving_policy

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = ("preflight", "list", "entries", "morning", "quote", "refresh", "results")
ALLOWED = frozenset({"jrdb", "jra_official"})
JST = dt.timezone(dt.timedelta(hours=9))


class NotReady(ValueError):
    pass


def require(value, code):
    if not value:
        raise NotReady(code)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_policy(path):
    path = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (path, *path.parents)), "POLICY_SYMLINK_REFUSED"
    )
    try:
        raw = path.read_bytes()
        policy = json.loads(raw)
    except (OSError, ValueError):
        raise NotReady("EXCLUSIVE_POLICY_UNREADABLE") from None
    require(isinstance(policy, dict), "EXCLUSIVE_POLICY_INVALID")
    require(policy.get("netkeiba_enabled") is False, "NETKEIBA_MUST_BE_DISABLED")
    require(policy.get("jrdb_enabled") is True, "JRDB_MUST_BE_ENABLED")
    require(
        policy.get("near_post_source") == "jra_official",
        "QUOTE_SOURCE_MUST_BE_OFFICIAL",
    )
    require(policy.get("shared_limiter_enabled") is True, "SHARED_LIMITER_REQUIRED")
    try:
        validate_serving_policy(policy)
    except ValueError:
        raise NotReady("SOURCE_CONTRACT_POLICY_REQUIRED") from None
    for key, floor in (
        ("jrdb_interval_seconds", 5),
        ("jra_official_interval_seconds", 5),
    ):
        value = policy.get(key)
        require(
            type(value) in (int, float) and math.isfinite(value) and value >= floor,
            "SOURCE_INTERVAL_INVALID",
        )
    return policy, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PrivateProfile:
    url: str
    database: str
    role: str


def read_profile(path):
    """Explicit private connection only; no DATABASE_URL/owner fallback or secret hash."""
    from dotenv import dotenv_values
    from sqlalchemy.engine import make_url

    path = Path(path).absolute()
    try:
        info = path.lstat()
        require(
            stat.S_ISREG(info.st_mode)
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_uid == os.geteuid()
            and info.st_nlink == 1
            and not any(p.is_symlink() for p in (path, *path.parents)),
            "PRIVATE_PROFILE_NOT_OWNED_0600",
        )
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "r") as stream:
            opened = os.fstat(stream.fileno())
            require(
                (opened.st_dev, opened.st_ino) == (info.st_dev, info.st_ino),
                "PRIVATE_PROFILE_CHANGED",
            )
            values = dotenv_values(stream=stream)
        database = values.get("HORSERACING_EXPECTED_DATABASE")
        role = values.get("HORSERACING_EXPECTED_ROLE")
        require(
            values.get("HORSERACING_ENDPOINT_CONFIRMED") == "true"
            and bool(database)
            and bool(role)
            and bool(values.get("DATABASE_URL")),
            "EXPLICIT_DATABASE_BINDING_REQUIRED",
        )
        url = make_url(values["DATABASE_URL"])
        require(
            url.drivername == "postgresql+psycopg"
            and url.database == database
            and url.username == role
            and bool(url.host)
            and url.port is not None
            and bool(url.password)
            and not url.query,
            "DATABASE_PROFILE_BINDING_DIFFERS",
        )
        return PrivateProfile(values["DATABASE_URL"], database, role)
    except NotReady:
        raise
    except (OSError, TypeError, ValueError):
        raise NotReady("PRIVATE_PROFILE_UNREADABLE") from None


def refuse_mapping_read(_connection, _cursor, statement, _parameters, _context, _many):
    if re.search(r"\bid_mappings\b", statement, re.IGNORECASE):
        raise NotReady("LEGACY_ID_MAPPING_READ_FORBIDDEN")


@contextmanager
def without_legacy_mapping_reads():
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    event.listen(Engine, "before_cursor_execute", refuse_mapping_read)
    try:
        yield
    finally:
        event.remove(Engine, "before_cursor_execute", refuse_mapping_read)


class OfficialPolicy:
    """Only the official fetcher is constructed; check source and policy at each send."""

    def __init__(self, delegate, path, expected_sha):
        self.delegate, self.path, self.expected_sha = delegate, path, expected_sha

    def __getattr__(self, key):
        return getattr(self.delegate, key)

    def pre_request(self, url):
        parsed = urlsplit(url)
        require(
            parsed.scheme == "https"
            and parsed.hostname in {"www.jra.go.jp", "jra.go.jp"}
            and parsed.username is None
            and parsed.password is None,
            "NON_OFFICIAL_HTTP_REFUSED",
        )
        require(
            strict_policy(self.path)[1] == self.expected_sha,
            "POLICY_CHANGED_BEFORE_SEND",
        )
        self.delegate.pre_request(url)
        require(
            strict_policy(self.path)[1] == self.expected_sha,
            "POLICY_CHANGED_BEFORE_SEND",
        )


class Backend:
    """Actual I/O is instantiated only after --send and private-profile checks."""

    requests_sent = 0

    def probe(self, profile, day):
        from sqlalchemy import create_engine, text

        engine = create_engine(profile.url)
        try:
            with engine.connect() as conn:
                conn.execute(
                    text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                )
                identity = conn.execute(
                    text("SELECT current_database(), current_user")
                ).one()
                require(
                    tuple(identity) == (profile.database, profile.role),
                    "DATABASE_IDENTITY_DIFFERS",
                )
                rows = [
                    dict(r)
                    for r in conn.execute(
                        text("""
                    SELECT rh.race_id,rh.horse_id,rh.horse_number,rh.running_style,
                           h.data_source,h.sire_line,h.damsire_line,p.source AS entry_source,
                           rp.source AS race_source
                    FROM race_horses rh JOIN races r USING(race_id)
                    JOIN horses h USING(horse_id)
                    LEFT JOIN race_horse_field_provenance p
                      ON p.race_id=rh.race_id AND p.horse_id=rh.horse_id AND p.field_group='entry_static'
                    LEFT JOIN race_field_provenance rp
                      ON rp.race_id=rh.race_id AND rp.field_group='race_static'
                    WHERE r.race_date=:day ORDER BY rh.race_id,rh.horse_number
                """),
                        {"day": day},
                    ).mappings()
                ]
                conn.rollback()
            reasons = set()
            if not rows:
                reasons.add("NO_NATIVE_ENTRIES_IN_DATABASE")
            for row in rows:
                if (
                    not re.fullmatch(r"\d{12}", row["race_id"])
                    or not re.fullmatch(r"\d{10}", row["horse_id"])
                    or row["horse_number"] is None
                ):
                    reasons.add("CANONICAL_ENTRY_IDENTITIES_REQUIRED")
                if any(
                    row[k] not in ALLOWED
                    for k in ("data_source", "entry_source", "race_source")
                ):
                    reasons.add("ENTRY_SOURCE_NOT_EXCLUSIVE")
                if row["running_style"] is not None and str(
                    row["running_style"]
                ) not in {"1", "2", "3", "4"}:
                    reasons.add("LEGACY_STYLE_VOCABULARY_PRESENT")
                if any(
                    row[k] is not None and not re.fullmatch(r"\d{4}", str(row[k]))
                    for k in ("sire_line", "damsire_line")
                ):
                    reasons.add("LEGACY_LINE_VOCABULARY_PRESENT")
            pairs = [(r["race_id"], r["horse_number"]) for r in rows]
            if len(pairs) != len(set(pairs)):
                reasons.add("AMBIGUOUS_ENTRY_FIELD")
            return {
                "race_ids": sorted({r["race_id"] for r in rows}),
                "entry_rows": len(rows),
                "exclusive_entry_scope": not reasons,
                "reasons": sorted(reasons),
            }
        finally:
            engine.dispose()

    def jra_startup(self, profile, policy_path):
        from horseracing_scrape.jra.policy import validate_startup

        context = validate_startup(policy_path=policy_path, database_url=profile.url)
        return {"jra_interval_seconds": context.interval_s, "requests_sent": 0}

    def results(self, profile, day, policy_path, policy_sha, race_ids):
        raise NotReady("NATIVE_SETTLEMENT_WRITER_NOT_REGISTERED")


def publish_bytes(folder, name, raw):
    original = Path(folder).absolute()
    require(
        not any(p.is_symlink() for p in (original, *original.parents)),
        "OUTPUT_OUTSIDE_CANONICAL_ARTIFACTS",
    )
    folder = original.resolve()
    require(
        folder.is_relative_to((ROOT / "artifacts").resolve()),
        "OUTPUT_OUTSIDE_CANONICAL_ARTIFACTS",
    )
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder.chmod(0o700)
    path = folder / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def publish(folder, name, body):
    return publish_bytes(
        folder,
        name,
        (
            json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        ).encode(),
    )


def run_manual(
    action,
    day,
    *,
    policy_path,
    database_profile,
    output,
    send=False,
    write_profile=None,
    backend=None,
    clock=lambda: dt.datetime.now(dt.UTC),
    race_id=None,
    model_config=None,
    entry_manifest=None,
    expected_entry_manifest_sha=None,
    service_backend=None,
    collect_entries=False,
):
    require(action in ACTIONS and type(send) is bool, "INVALID_MANUAL_ACTION")
    if action in {"entries", "quote", "refresh", "results"}:
        from .service import DEFAULT_MODEL_CONFIG, run_service

        return run_service(
            action,
            day,
            race_id=race_id,
            policy_path=policy_path,
            database_profile=database_profile,
            output=output,
            send=send,
            write_profile=write_profile,
            clock=clock,
            model_config=model_config or DEFAULT_MODEL_CONFIG,
            entry_manifest=entry_manifest,
            expected_entry_manifest_sha=expected_entry_manifest_sha,
            backend=service_backend,
            collect_entries=collect_entries,
        )
    day = dt.date.fromisoformat(str(day))
    result = {
        "kind": "SOURCE_EXCLUSIVE180_MANUAL_V1",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "action": action,
        "day": str(day),
        "checked_at": clock().isoformat(),
        "status": "NOT_READY",
        "requests_sent": 0,
        "business_rows_written": 0,
        "business_write_state": "NOT_STARTED",
        "database_connected": False,
        "send_requested": send,
        "owner_fallback": False,
        "automatic_retry": False,
        "netkeiba_requests": 0,
        "full_training_and_prediction_migration_proven": False,
        "reasons": [],
    }
    try:
        policy, fingerprint = strict_policy(policy_path)
        plan = {
            **result,
            "status": "PLAN_ONLY",
            "policy_path": str(Path(policy_path).absolute()),
            "policy_sha": fingerprint,
            "database_profile_path": str(Path(database_profile).absolute()),
            "write_profile": write_profile,
            "allowed_sources": sorted(ALLOWED),
            "operations": {
                "preflight": ["read_only_database_binding", "jra_startup"],
                "list": ["read_only_database_race_list"],
                "morning": [
                    "read_only_database_binding",
                    "jra_startup",
                    "native_morning_builder_required",
                ],
            }[action],
        }
        publish(output, "plan.json", plan)
        result["policy_sha"] = fingerprint
        if not send:
            result.update(status="DRY_RUN", reasons=["NO_SEND_REQUESTED"])
        else:
            profile = read_profile(database_profile)
            backend = backend or Backend()
            scope = backend.probe(profile, day)
            result.update(database_connected=True, entry_scope=scope)
            require(scope["exclusive_entry_scope"], "EXCLUSIVE_ENTRY_SCOPE_NOT_READY")
            require(
                strict_policy(policy_path)[1] == fingerprint,
                "POLICY_CHANGED_BEFORE_EXECUTION",
            )
            if action == "list":
                result["status"] = "READ_ONLY_LISTED"
            elif action in {"preflight", "morning"}:
                result["jra_startup"] = backend.jra_startup(profile, Path(policy_path))
                result["status"] = "READ_ONLY_PREFLIGHT_PASS"
                if action == "morning":
                    raise NotReady("NATIVE_MORNING_USE_DEDICATED_CLI")
            else:
                raise NotReady("INVALID_READ_ONLY_ACTION")

    except Exception as error:
        from .service import safe_reason

        reason = safe_reason(error, extra_types=(NotReady,))
        result.update(status="NOT_READY", reasons=[reason])
        result["requests_sent"] = getattr(
            backend, "requests_sent", result["requests_sent"]
        )
    publish(output, "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--date", required=True, type=dt.date.fromisoformat)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--database-profile", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--write-profile", choices=("current", "jrdb_canonical"))
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--race-id")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--entry-manifest", type=Path)
    parser.add_argument("--entry-manifest-sha")
    parser.add_argument("--collect-entries", action="store_true")
    args = parser.parse_args(argv)
    if args.action in {"entries", "quote", "refresh", "results"}:
        from .service import main as service_main

        native_args = [
            "--action",
            args.action,
            "--date",
            args.date.isoformat(),
            "--policy",
            str(args.policy),
            "--database-profile",
            str(args.database_profile),
            "--out",
            str(args.out),
        ]
        for flag, value in (
            ("--race-id", args.race_id),
            ("--model-config", args.model_config),
            ("--entry-manifest", args.entry_manifest),
            ("--entry-manifest-sha", args.entry_manifest_sha),
            ("--write-profile", args.write_profile),
        ):
            if value is not None:
                native_args.extend((flag, str(value)))
        if args.send:
            native_args.append("--send")
        if args.collect_entries:
            native_args.append("--collect-entries")
        return service_main(native_args)
    try:
        result = run_manual(
            args.action,
            args.date,
            policy_path=args.policy,
            database_profile=args.database_profile,
            output=args.out,
            send=args.send,
            write_profile=args.write_profile,
            race_id=args.race_id,
            model_config=args.model_config,
            entry_manifest=args.entry_manifest,
            expected_entry_manifest_sha=args.entry_manifest_sha,
            collect_entries=args.collect_entries,
        )
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "action",
                        "day",
                        "status",
                        "requests_sent",
                        "business_rows_written",
                        "business_write_state",
                        "database_connected",
                        "owner_fallback",
                        "reasons",
                    )
                },
                sort_keys=True,
            )
        )
        return 2 if result["status"] == "NOT_READY" else 0
    except Exception as error:
        from .service import safe_reason

        print(
            json.dumps(
                {
                    "status": "NOT_READY",
                    "reason": safe_reason(error, extra_types=(NotReady,)),
                    "requests_sent": 0,
                    "owner_fallback": False,
                },
                sort_keys=True,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
