"""Prepare and maintain pinned native-source deployment documents (no HTTP or model fits)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from contextlib import contextmanager
from pathlib import Path

from horseracing_eval import source_exclusive180 as C
from horseracing_training.jrdb_feature_cycle179 import features
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180 import production, runner
from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
    require,
)

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    value = json.loads(Path(path).read_bytes())
    require(isinstance(value, dict), "DEPLOYMENT_OBJECT_REQUIRED")
    return value


def prepare(
    *,
    registration,
    quality_path,
    quality_review_path,
    history_root,
    output,
    policy_path,
    calendar_path,
):
    reg = runner.validate_registration(registration)
    quality, review = read(quality_path), read(quality_review_path)
    require(
        quality.get("status") == "PASS"
        and quality.get("registration_sha") == reg["registration_sha"]
        and quality.get("source_contract_sha") == CONTRACT_SHA
        and quality.get("legacy_mapping_dependency") is False
        and len(quality.get("fit_audit", [])) == 120,
        "QUALITY_NOT_DEPLOYABLE",
    )
    require(
        review.get("status") == "PASS"
        and review.get("registration_sha") == reg["registration_sha"]
        and review.get("quality_file_sha") == runner.file_sha(quality_path),
        "INDEPENDENT_QUALITY_REVIEW_REQUIRED",
    )
    root = Path(history_root).absolute()
    fast_path = root / "fast-history-seal.json"
    if not fast_path.exists():
        fast_path = root / "fast-history-seal-v2.json"
    manifest, fast = read(root / "manifest.json"), read(fast_path)
    from horseracing_eval.source_calendar180 import validate_official_calendar_receipt

    calendar = read(calendar_path)
    validate_official_calendar_receipt(
        calendar, raw_verify=lambda r: runner.file_sha(r["path"]) == r["sha256"]
    )
    require(
        manifest.get("calendar_receipt_file_sha") == runner.file_sha(calendar_path),
        "HISTORY_CALENDAR_DIFFERS",
    )
    require(
        manifest.get("status") == "DATA_READY"
        and manifest.get("source_contract_sha") == CONTRACT_SHA
        and manifest.get("raw_file_sha") == runner.file_sha(root / "raw.parquet")
        and fast.get("manifest_file_sha") == runner.file_sha(root / "manifest.json")
        and fast.get("raw_rows_sha") == manifest["raw_rows_sha"]
        and fast.get("raw_file_sha") == manifest["raw_file_sha"]
        and fast.get("canonical_verified_before_sealing") is True
        and fast.get("seal_sha")
        == identity_sha({k: v for k, v in fast.items() if k != "seal_sha"}),
        "HISTORY_NOT_DEPLOYABLE",
    )
    import pandas as pd
    from horseracing_live.source_exclusive180_seal import (
        fast_frame_sha,
        fast_seal_runtime,
    )
    from horseracing_training.source_exclusive180.dataset import native_frame_sha

    raw_history = pd.read_parquet(root / "raw.parquet")
    require(
        native_frame_sha(raw_history) == manifest["raw_rows_sha"]
        and fast_frame_sha(raw_history) == fast["fast_frame_sha"]
        and fast_seal_runtime() == fast["frame_sha_runtime"]
        and runner.file_sha(
            ROOT / "live/src/horseracing_live/source_exclusive180_seal.py"
        )
        == fast["seal_source_sha"],
        "HISTORY_ACTUAL_CONTENT_SEAL_DIFFERS",
    )
    del raw_history
    training_root = Path(reg["artifact_root"])
    require(
        read(training_root / "complete.json").get("status") == "TRAINING_COMPLETE",
        "TRAINING_NOT_COMPLETE",
    )
    completed = {}
    for head, count in production.SEEDS.items():
        completed[head] = []
        for seed in range(1, count + 1):
            done = read(
                training_root / "completed" / f"{head}/year=2026/seed={seed}.json"
            )
            require(
                done.get("receipt_sha")
                == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"})
                and done.get("registration_sha") == reg["registration_sha"],
                "DEPLOYMENT_SEED_RECEIPT_INVALID",
            )
            completed[head].append(done["receipt_sha"])
    source_paths = set(production.required_code_paths())
    source_paths.update(
        str(ROOT / name)
        for name in (
            "scripts/source_exclusive180/service.py",
            "scripts/source_exclusive180/activate.py",
            "scripts/source_exclusive180/cutover.py",
            "scripts/source_exclusive180/manual.py",
            "scripts/source_exclusive180/morning.py",
            "scripts/source_exclusive180/reasons.py",
            "scripts/source_exclusive180/official.py",
            "scripts/source_exclusive180/entries.py",
            "scripts/source_exclusive180/entries_collect.py",
            "scripts/source_exclusive180/settlement.py",
            "scripts/source_operations_172.py",
            "ops/src/horseracing_ops/source_exclusive180.py",
            "ops/src/horseracing_ops/worker.py",
            "api/src/horseracing_api/source_exclusive180.py",
            "api/src/horseracing_api/app.py",
            "eval/src/horseracing_eval/source_exclusive180.py",
            "eval/src/horseracing_eval/source_calendar180.py",
            "db/src/horseracing_db/source_guard180.py",
            "live/src/horseracing_live/cli.py",
            "live/src/horseracing_live/__main__.py",
            "training/src/horseracing_training/cli.py",
            "training/src/horseracing_training/jrdb_feature_cycle179/cli.py",
            "scripts/jrdb179_forward/__main__.py",
            "scripts/jrdb179_adopt.py",
            "scrape/src/horseracing_scrape/cli.py",
            "scrape/src/horseracing_scrape/jra/cli.py",
            "scrape/src/horseracing_scrape/jrdb/cli.py",
            "serving/src/horseracing_serving/cli.py",
            "betting/src/horseracing_betting/cli.py",
            "features/src/horseracing_features/cli.py",
            "scripts/source_exclusive180/rolling_history.py",
            "scripts/source_exclusive_ops.sh",
        )
    )
    extra = [c for group in ("T2", "M1") for c in features.GROUP_FEATURES[group]]
    anchor = read(
        ROOT
        / "artifacts/jrdb-feature-cycle179/operations/forward-preparation-20261115/index-evidence/approval-anchor.json"
    )
    watermark = dict(manifest["history_watermark"])
    watermark["verified_through"] = watermark["through"]
    document = {
        "schema_version": "source-exclusive180-deployment-v1",
        "status": "ACTIVE",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "legacy_model_fallback_allowed": False,
        "authorization_basis": "USER_REQUESTED_EXCLUSIVE_SOURCES_WITH_FIXED_QUALITY_GATE",
        "activated_at": dt.datetime.now(dt.UTC).isoformat(),
        "model_year": 2026,
        "serving_from": "2026-11-09",
        "serving_through": "2026-12-31",
        "registration_path": str(Path(registration).absolute()),
        "registration_file_sha": runner.file_sha(registration),
        "registration_sha": reg["registration_sha"],
        "quality_path": str(Path(quality_path).absolute()),
        "quality_file_sha": runner.file_sha(quality_path),
        "quality_review_path": str(Path(quality_review_path).absolute()),
        "quality_review_file_sha": runner.file_sha(quality_review_path),
        "completed_receipt_shas": completed,
        "history_watermark": watermark,
        "history_manifest_path": str(root / "manifest.json"),
        "history_manifest_file_sha": runner.file_sha(root / "manifest.json"),
        "history_raw_path": str(root / "raw.parquet"),
        "history_raw_file_sha": runner.file_sha(root / "raw.parquet"),
        "history_raw_rows_sha": manifest["raw_rows_sha"],
        "history_fast_seal_path": str(fast_path),
        "history_fast_seal_file_sha": runner.file_sha(fast_path),
        "official_calendar_path": str(Path(calendar_path).absolute()),
        "official_calendar_file_sha": runner.file_sha(calendar_path),
        "official_calendar": calendar,
        "entry_receipts": {},
        "morning_inputs": {},
        "additional_schema_sha": identity_sha(
            {
                "base_schema": features.SCHEMA_SHA,
                "groups": ("T2", "M1"),
                "feature_order": tuple(extra),
            }
        ),
        "additional_builder_sha": features._builder_sha(),
        "trusted_t2_review_sha": anchor["trusted_review_sha"],
        "code_hashes": {path: runner.file_sha(path) for path in sorted(source_paths)},
        "prospective_roi_proven": False,
        "historical_point_in_time_proven": False,
    }
    existing_path = ROOT / "config/source-exclusive-model180.json"
    first_cutover = document["activated_at"]
    if existing_path.exists():
        existing = read(existing_path)
        require(
            existing.get("activation_sha")
            == C.digest({k: v for k, v in existing.items() if k != "activation_sha"})
            and existing.get("source_contract_sha") == CONTRACT_SHA,
            "EXISTING_SOURCE_ACTIVATION_INVALID",
        )
        first_cutover = existing.get("source_mode_started_at", existing["activated_at"])
    document["source_mode_started_at"] = first_cutover
    document["activation_sha"] = C.digest(document)
    policy = C.load_policy(policy_path)
    C.validate_activation(
        document,
        policy=policy,
        quality=quality,
        quality_file_sha=runner.file_sha(quality_path),
        day=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date(),
    )
    production.load_native_production(
        registration,
        expected_registration_file_sha=runner.file_sha(registration),
        quality_path=quality_path,
        expected_quality_file_sha=runner.file_sha(quality_path),
        activation=document,
        expected_activation_sha=identity_sha(document),
    )
    path = Path(output).absolute()
    ArtifactStore(path.parent).write_json(path.name, document)
    return document


_UNSPECIFIED_ENTRY = object()


@contextmanager
def entry_registration_lock(config_path):
    """Serialize entry writes and publication with native morning registration."""
    import fcntl
    import stat

    config_path = Path(config_path).absolute()
    lock_path = Path(str(config_path) + ".morning180.lock")
    require(
        not any(p.is_symlink() for p in (config_path, lock_path, *lock_path.parents)),
        "NATIVE_CONFIG_LOCK_SYMLINK",
    )
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    locked = False
    try:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600,
            "NATIVE_CONFIG_LOCK_INVALID",
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            raise ValueError("NATIVE_CONFIG_REGISTRATION_BUSY") from None
        yield
    finally:
        if locked:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def register_entry(*, config_path, receipt_path, expected_receipt_sha, output=None):
    with entry_registration_lock(config_path):
        return _register_entry_locked(
            config_path=config_path, receipt_path=receipt_path,
            expected_receipt_sha=expected_receipt_sha, output=output,
        )


def _register_entry_locked(
    *, config_path, receipt_path, expected_receipt_sha, output=None,
    expected_entry=_UNSPECIFIED_ENTRY,
):
    """Approve a committed native entry receipt without altering model/source quality."""
    import hashlib

    config_path, receipt_path = (
        Path(config_path).absolute(),
        Path(receipt_path).absolute(),
    )
    before = config_path.read_bytes()
    config, receipt = read(config_path), read(receipt_path)
    require(
        config.get("status") == "ACTIVE"
        and config.get("activation_sha")
        == C.digest({k: v for k, v in config.items() if k != "activation_sha"}),
        "ACTIVE_MODEL_CONFIG_REQUIRED",
    )
    require(
        runner.file_sha(receipt_path) == expected_receipt_sha
        and receipt.get("status") == "COMMITTED"
        and receipt.get("source_contract_sha") == CONTRACT_SHA
        and receipt.get("source_contract_version") == VERSION
        and receipt.get("write_profile") == "current"
        and receipt.get("decode_profile") == "jrdb_canonical"
        and receipt.get("legacy_mapping_dependency") is False,
        "COMMITTED_NATIVE_ENTRY_RECEIPT_REQUIRED",
    )
    # Validate every approved race before any configuration or archive is written.
    from .official import _field as validate_entry_scope
    from horseracing_live.source_exclusive180 import JRDB_COLUMNS
    import re

    try:
        day = dt.date.fromisoformat(receipt["day"])
        observed = dt.datetime.fromisoformat(receipt["observed_at"])
        rows = receipt.get("native_rows")
        require(
            isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows)
            and type(receipt.get("entries")) is int
            and type(receipt.get("races")) is int
            and receipt.get("horse_master_used_as_identity_only") is True
            and observed.tzinfo is not None and observed.utcoffset() is not None
            and observed <= dt.datetime.now(dt.UTC),
            "COMMITTED_NATIVE_ENTRY_FIELD_INVALID",
        )
        ids = sorted({row["race_id"] for row in rows})
        fields = validate_entry_scope(receipt, identity_sha(receipt), day, ids)
        for rid, field in fields.items():
            posts = set()
            for row in field.values():
                post = dt.datetime.fromisoformat(row["post_time"])
                require(
                    set(JRDB_COLUMNS) <= set(row)
                    and row.get("race_date") == day.isoformat()
                    and rid[:4] == str(day.year)
                    and row.get("venue_code") == rid[4:6]
                    and type(row.get("race_number")) is int
                    and row["race_number"] == int(rid[-2:])
                    and row.get("entry_status") in {"started", "cancelled"}
                    and all(
                        row.get(kind + "_id") is None
                        or re.fullmatch(r"jrdb:" + kind + r":[0-9]{5}", str(row[kind + "_id"]))
                        for kind in ("jockey", "trainer")
                    )
                    and post.tzinfo is not None and post.utcoffset() is not None
                    and post.astimezone(dt.timezone(dt.timedelta(hours=9))).date() == day,
                    "COMMITTED_NATIVE_ENTRY_FIELD_INVALID",
                )
                posts.add(post)
            require(len(posts) == 1, "COMMITTED_NATIVE_ENTRY_FIELD_INVALID")
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError("COMMITTED_NATIVE_ENTRY_FIELD_INVALID") from None
    require(
        expected_entry is _UNSPECIFIED_ENTRY
        or config["entry_receipts"].get(receipt["day"]) == expected_entry,
        "NATIVE_ENTRY_REGISTRATION_CHANGED",
    )
    config["entry_receipts"][receipt["day"]] = {
        "path": str(receipt_path),
        "file_sha": expected_receipt_sha,
        "semantic_sha": identity_sha(receipt),
    }
    config.pop("activation_sha")
    config["activation_sha"] = C.digest(config)
    destination = Path(output).absolute() if output else config_path
    require(
        not any(p.is_symlink() for p in (destination, *destination.parents))
        and config_path.read_bytes() == before,
        "NATIVE_CONFIG_CHANGED_BEFORE_REGISTER",
    )
    # Keep byte-exact old configurations for historical receipt verification and rollback.
    archive = ROOT / "artifacts/source-exclusive180/deployment/config-archive"
    ArtifactStore(archive).write_bytes(
        hashlib.sha256(before).hexdigest() + ".json", before
    )
    raw = (
        json.dumps(
            config,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    temporary = destination.with_name(destination.name + ".native180-tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        require(config_path.read_bytes() == before, "NATIVE_CONFIG_CHANGED_BEFORE_REGISTER")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("prepare")
    for name in (
        "registration",
        "quality",
        "quality-review",
        "history-root",
        "output",
        "policy",
        "calendar",
    ):
        make.add_argument("--" + name, required=True, type=Path)
    entry = sub.add_parser("register-entry")
    entry.add_argument("--config", required=True, type=Path)
    entry.add_argument("--receipt", required=True, type=Path)
    entry.add_argument("--receipt-sha", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(
            registration=args.registration,
            quality_path=args.quality,
            quality_review_path=args.quality_review,
            history_root=args.history_root,
            output=args.output,
            policy_path=args.policy,
            calendar_path=args.calendar,
        )
    else:
        result = register_entry(
            config_path=args.config,
            receipt_path=args.receipt,
            expected_receipt_sha=args.receipt_sha,
        )
    print(
        json.dumps(
            {"status": result["status"], "activation_sha": result["activation_sha"]}
        )
    )


if __name__ == "__main__":
    main()
