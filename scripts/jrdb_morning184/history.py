"""Advance native history from selected entry originals and archived JRA results.

The existing numerical recipe is reused without changing research or runtime
source files. Only a complete cumulative history may replace the deployment's
history pointers. A current-day morning seal makes that replacement immutable.
"""

from __future__ import annotations

import copy
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
import re
import stat
import tempfile
import uuid
from numbers import Integral
from pathlib import Path

import pandas as pd
from horseracing_eval import source_exclusive180 as contract
from horseracing_live import source_exclusive180_seal as seals
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.dataset import native_frame_sha

from scripts.source_exclusive180 import history as original
from scripts.source_exclusive180 import rolling_history as rolling
from scripts.source_exclusive180.entries import decode_native_entries

JST = dt.timezone(dt.timedelta(hours=9))
KINDS = ("BAC", "KYI", "UKC")


class HistoryNotReady(ValueError):
    """Only fixed first-party reason codes leave this module."""


def require(ok, reason):
    if not ok:
        raise HistoryNotReady(reason)


def setting(settings, name, default=None):
    return (
        settings.get(name, default)
        if isinstance(settings, dict)
        else getattr(settings, name, default)
    )


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path):
    value = Path(path).absolute()
    require(
        value.is_file() and not any(p.is_symlink() for p in (value, *value.parents)),
        "HISTORY_REGULAR_FILE_REQUIRED",
    )
    return value


def read(path, expected=None):
    path = regular(path)
    require(expected is None or file_sha(path) == expected, "HISTORY_INPUT_BYTES_CHANGED")
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), "HISTORY_JSON_OBJECT_REQUIRED")
    return value


def instant(clock):
    now = clock()
    require(
        isinstance(now, dt.datetime) and now.tzinfo is not None and now.utcoffset() is not None,
        "HISTORY_AWARE_CLOCK_REQUIRED",
    )
    return now


def _paths(settings):
    owner = Path(setting(settings, "owner_root")).absolute()
    config = Path(
        setting(settings, "model_config_path", setting(settings, "model_config"))
    ).absolute()
    policy = Path(setting(settings, "policy_path")).absolute()
    artifacts = Path(setting(settings, "artifact_root")).absolute()
    require(artifacts.is_relative_to(owner / "artifacts"), "HISTORY_ARTIFACT_SCOPE_INVALID")
    return owner, config, policy, artifacts


def _verify_fast_seal(config):
    seal = read(config["history_fast_seal_path"], config["history_fast_seal_file_sha"])
    require(
        seal.get("status") == "NATIVE_HISTORY_FAST_SEAL_READY"
        and seal.get("seal_sha") == identity_sha({k: v for k, v in seal.items() if k != "seal_sha"})
        and seal.get("source_contract_sha") == contract.CONTRACT_SHA
        and seal.get("source_contract_version") == contract.VERSION
        and seal.get("manifest_file_sha") == config["history_manifest_file_sha"]
        and seal.get("raw_file_sha") == config["history_raw_file_sha"]
        and seal.get("raw_rows_sha") == config["history_raw_rows_sha"]
        and seal.get("canonical_verified_before_sealing") is True
        and seal.get("frame_sha_codec") == seals.FAST_FRAME_CODEC
        and seal.get("frame_sha_runtime") == seals.fast_seal_runtime()
        and seal.get("seal_source_sha") == file_sha(seals.__file__),
        "HISTORY_BASE_FAST_SEAL_INVALID",
    )
    return seal


def _context(settings, target):
    owner, config_path, policy_path, artifacts = _paths(settings)
    config = read(config_path)
    require(
        config.get("activation_sha")
        == identity_sha({k: v for k, v in config.items() if k != "activation_sha"}),
        "HISTORY_ACTIVATION_CHANGED",
    )
    require(
        config.get("status") == "ACTIVE"
        and config.get("source_contract_sha") == contract.CONTRACT_SHA
        and config.get("source_contract_version") == contract.VERSION,
        "HISTORY_SOURCE_CONTRACT_REQUIRED",
    )
    require(
        all(file_sha(regular(p)) == h for p, h in config.get("code_hashes", {}).items())
        and bool(config.get("code_hashes")),
        "HISTORY_RUNTIME_SOURCE_CHANGED",
    )
    policy = contract.load_policy(policy_path)
    require(policy.get("collection_paused") is False, "HISTORY_COLLECTION_PAUSED")
    manifest = read(config["history_manifest_path"], config["history_manifest_file_sha"])
    require(
        manifest.get("status") == "DATA_READY"
        and manifest.get("identity_bytes_verified") is True
        and manifest.get("legacy_id_fallback") is False
        and manifest.get("source_contract_sha") == contract.CONTRACT_SHA
        and manifest.get("source_contract_version") == contract.VERSION
        and manifest.get("raw_file_sha") == config["history_raw_file_sha"]
        and manifest.get("raw_rows_sha") == config["history_raw_rows_sha"],
        "HISTORY_BASE_MANIFEST_INVALID",
    )
    require(
        file_sha(regular(config["history_raw_path"])) == config["history_raw_file_sha"],
        "HISTORY_BASE_RAW_CHANGED",
    )
    _verify_fast_seal(config)
    calendar = rolling.load_calendar(
        config["official_calendar_path"],
        expected_sha=config["official_calendar_file_sha"],
    )
    watermark = config["history_watermark"]
    through = dt.date.fromisoformat(watermark["verified_through"])
    require(
        watermark.get("through") == through.isoformat()
        and manifest["history_watermark"]["through"] == through.isoformat()
        and watermark.get("base_through") == "2026-11-08"
        and through < target,
        "HISTORY_BASE_WATERMARK_INVALID",
    )
    require(
        dt.date.fromisoformat(config["serving_from"])
        <= target
        <= dt.date.fromisoformat(config["serving_through"]),
        "HISTORY_TARGET_OUTSIDE_SERVING_WINDOW",
    )
    required = list(
        contract_required_days(dt.date(2026, 11, 8), target - dt.timedelta(days=1), calendar)
    )
    missing = [day for day in required if day > through]
    quality = read(config["quality_path"], config["quality_file_sha"])
    # The first pending meeting only needs the already verified result history.
    # Registration below validates the completed history against the target day.
    contract.validate_activation(
        config,
        policy=policy,
        quality=quality,
        quality_file_sha=config["quality_file_sha"],
        day=missing[0] if missing else target,
    )
    return (
        owner,
        config_path,
        policy_path,
        artifacts,
        config,
        manifest,
        calendar,
        required,
        missing,
    )


def contract_required_days(start, through, calendar):
    from horseracing_eval.source_calendar180 import required_history_days

    return required_history_days(start, through, calendar)


def _entry(settings, config, day):
    owner, _, _, artifacts = _paths(settings)
    metadata = config.get("entry_receipts", {}).get(day.isoformat(), {})
    require(
        set(metadata) >= {"path", "file_sha", "semantic_sha"},
        "HISTORY_PRIOR_ENTRY_NOT_REGISTERED",
    )
    entry = read(metadata["path"], metadata["file_sha"])
    require(
        identity_sha(entry) == metadata["semantic_sha"]
        and entry.get("status") == "COMMITTED"
        and entry.get("day") == day.isoformat()
        and entry.get("decode_profile") == "jrdb_canonical"
        and entry.get("source_contract_sha") == contract.CONTRACT_SHA
        and entry.get("legacy_mapping_dependency") is False,
        "HISTORY_PRIOR_ENTRY_CHANGED",
    )
    receipt_parent = Path(metadata["path"]).parent
    candidates = [
        artifacts / day.isoformat() / "morning/collector/entry-manifest.json",
        receipt_parent / "entry-manifest.json",
        receipt_parent.parent / "collector/entry-manifest.json",
        receipt_parent / "jrdb-entries/entry-manifest.json",
        # Found from the registered receipt, whoever asks (the eve forecast passes its own
        # artifact root): <runs>/<day>/morning/entries/attempt-NNNN/ -> <runs>/<day>/morning/collector/
        receipt_parent.parent.parent / "collector/entry-manifest.json",
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        manifest = read(candidate)
        require(
            manifest.get("source_contract_sha") == contract.CONTRACT_SHA
            and manifest.get("day") == day.isoformat(),
            "HISTORY_ENTRY_MANIFEST_SCOPE_INVALID",
        )
        files = manifest.get("files", {})
        require(set(files) == set(KINDS), "HISTORY_ENTRY_RAW_SET_INVALID")
        paths, hashes = {}, {}
        for kind in KINDS:
            item = files[kind]
            path = regular(item["path"])
            require(
                path.is_relative_to(owner / "artifacts")
                and item.get("source") == "jrdb"
                and item["sha256"] == entry["raw_sha256"][kind]
                and file_sha(path) == item["sha256"],
                "HISTORY_SELECTED_ENTRY_RAW_CHANGED",
            )
            paths[kind], hashes[kind] = path, item["sha256"]
        return entry, decode_native_entries(files=paths, approved_shas=hashes, day=day)
    raise HistoryNotReady("HISTORY_SELECTED_ENTRY_RAW_MISSING")


def _pages(owner, days):
    return original.inventory_saved_results([owner / "artifacts/jra_archive"], days=days)[0]


def _page_venues(pages):
    from horseracing_scrape.jra.fetch import _decode
    from horseracing_scrape.jra.parse.results import parse_results_day

    result = set()
    for page in pages:
        parsed = parse_results_day(_decode(page.path.read_bytes(), None), expected_date=page.day)
        result.add((page.day, parsed.venue_code))
    return result


def _native_results(settings, day, race_id, out, clock):
    from scripts.source_exclusive180.service import run_service

    return run_service(
        "results",
        day,
        race_id=race_id,
        policy_path=setting(settings, "policy_path"),
        database_profile=setting(settings, "database_profile"),
        output=out,
        model_config=setting(settings, "model_config_path", setting(settings, "model_config")),
        send=True,
        clock=clock,
    )


def merge_watermark(previous, incremental, required):
    """Keep the source contract's cumulative 11/08 anchor, including all old coverage."""
    require(
        incremental.get("status") == "NATIVE_HISTORY_COMPLETE"
        and incremental.get("unexplained_races") == 0
        and incremental.get("unresolved_count") == 0,
        "HISTORY_INCREMENT_NOT_COMPLETE",
    )
    coverage = copy.deepcopy(previous["race_coverage"]) + copy.deepcopy(
        incremental["race_coverage"]
    )
    require(
        len({r["race_id"] for r in coverage}) == len(coverage),
        "HISTORY_COVERAGE_DUPLICATE",
    )
    require(
        all(
            r.get("state") in {"published", "excluded_obstacle_scope"}
            and r.get("expected_entries") == r.get("observed_entries")
            for r in coverage
        ),
        "HISTORY_CANCELLED_OR_INCOMPLETE_SCOPE_UNSUPPORTED",
    )
    days = list(previous["history_days"]) + list(incremental["history_days"])
    require(
        days == sorted(set(days)) == [d.isoformat() for d in required],
        "HISTORY_CUMULATIVE_DAYS_DIFFER",
    )
    merged = copy.deepcopy(previous)
    merged.update(incremental)
    merged.update(
        base_through="2026-11-08",
        history_days=days,
        race_coverage=coverage,
        expected_races=len(coverage),
        explained_races=len(coverage),
        verified_through=incremental["through"],
    )
    for key in ("rows_added",):
        merged[key] = previous.get(key, 0) + incremental.get(key, 0)
    merged["explicitly_unavailable"] = {
        k: previous.get("explicitly_unavailable", {}).get(k, 0)
        + incremental.get("explicitly_unavailable", {}).get(k, 0)
        for k in set(previous.get("explicitly_unavailable", {}))
        | set(incremental.get("explicitly_unavailable", {}))
    }
    return merged


def _publish_history(store, result, watermark, config, incremental):
    storage = result.raw_rows.copy()
    for column in storage:
        if storage[column].dtype == object:
            values = storage[column].dropna().to_list()
            require(
                not any(isinstance(value, (dict, list, tuple)) for value in values),
                "HISTORY_NONSCALAR_STORAGE_REFUSED",
            )
            if values and all(
                isinstance(value, Integral) and not isinstance(value, bool) for value in values
            ):
                storage[column] = pd.array(storage[column], dtype="Int64")
    require(
        native_frame_sha(storage) == watermark["raw_rows_sha"],
        "HISTORY_STORAGE_NORMALIZATION_CHANGED_VALUES",
    )
    # The production consumer uses direct pandas.read_parquet: no tagged codec.
    buffer = io.BytesIO()
    storage.to_parquet(buffer, index=False)
    raw_path = store.write_bytes("raw.parquet", buffer.getvalue())
    require(
        native_frame_sha(pd.read_parquet(raw_path)) == watermark["raw_rows_sha"],
        "HISTORY_SAVED_RAW_REPLAY_DIFFERS",
    )
    increment_path = store.write_json("incremental-receipt.json", incremental)
    watermark_path = store.write_json("history-watermark-receipt.json", watermark)
    manifest = {
        "status": "DATA_READY",
        "source_contract_version": contract.VERSION,
        "source_contract_sha": contract.CONTRACT_SHA,
        "identity_bytes_verified": True,
        "legacy_id_fallback": False,
        "raw_file_sha": file_sha(raw_path),
        "raw_rows_sha": watermark["raw_rows_sha"],
        "history_watermark": watermark,
        "history_watermark_receipt_file_sha": file_sha(watermark_path),
        "base_receipt_file_sha": config["history_manifest_file_sha"],
        "base_receipt_path": config["history_manifest_path"],
        "incremental_receipt_file_sha": file_sha(increment_path),
        "calendar_receipt_file_sha": config["official_calendar_file_sha"],
        "historical_revised": True,
        "point_in_time_verified": False,
    }
    manifest_path = store.write_json("manifest.json", manifest)
    reloaded = pd.read_parquet(raw_path)
    seal = {
        "status": "NATIVE_HISTORY_FAST_SEAL_READY",
        "source_contract_version": contract.VERSION,
        "source_contract_sha": contract.CONTRACT_SHA,
        "manifest_file_sha": file_sha(manifest_path),
        "raw_file_sha": file_sha(raw_path),
        "raw_rows_sha": native_frame_sha(reloaded),
        "canonical_verified_before_sealing": True,
        "frame_sha_codec": seals.FAST_FRAME_CODEC,
        "frame_sha_runtime": seals.fast_seal_runtime(),
        "fast_frame_sha": seals.fast_frame_sha(reloaded),
        "seal_source_sha": file_sha(seals.__file__),
    }
    seal["seal_sha"] = identity_sha(seal)
    seal_path = store.write_json("fast-history-seal.json", seal)
    return {
        "history_manifest_path": str(manifest_path),
        "history_manifest_file_sha": file_sha(manifest_path),
        "history_raw_path": str(raw_path),
        "history_raw_file_sha": file_sha(raw_path),
        "history_raw_rows_sha": watermark["raw_rows_sha"],
        "history_fast_seal_path": str(seal_path),
        "history_fast_seal_file_sha": file_sha(seal_path),
        "history_watermark": watermark,
    }


def _register(config_path, expected_bytes, changes, target, policy_path):
    """The same lock as entries/T2/T1 registration; no stale read may overwrite them."""
    lock = config_path.with_name(config_path.name + ".morning180.lock")
    require(not lock.is_symlink(), "HISTORY_CONFIG_LOCK_INVALID")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600,
            "HISTORY_CONFIG_LOCK_INVALID",
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HistoryNotReady("HISTORY_CONFIG_REGISTRATION_BUSY") from None
        require(
            config_path.read_bytes() == expected_bytes,
            "HISTORY_CONFIG_CONCURRENTLY_CHANGED",
        )
        config = read(config_path)
        require(
            target.isoformat() not in config.get("morning_inputs", {})
            and target.isoformat() not in config.get("workout_inputs", {}),
            "HISTORY_CURRENT_DAY_ALREADY_SEALED",
        )
        config.update(changes)
        config["activation_sha"] = identity_sha(
            {k: v for k, v in config.items() if k != "activation_sha"}
        )
        quality = read(config["quality_path"], config["quality_file_sha"])
        owner = config_path.parent.parent
        contract.validate_activation(
            config,
            policy=contract.load_policy(policy_path),
            quality=quality,
            quality_file_sha=config["quality_file_sha"],
            day=target,
        )
        archive = ArtifactStore(owner / "artifacts/source-exclusive180/deployment/config-archive")
        archive.write_bytes(hashlib.sha256(expected_bytes).hexdigest() + ".json", expected_bytes)
        raw = (
            json.dumps(
                config,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
            + b"\n"
        )
        descriptor, temporary = tempfile.mkstemp(prefix=".history184-", dir=config_path.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, 0o600)
            require(
                config_path.read_bytes() == expected_bytes,
                "HISTORY_CONFIG_CONCURRENTLY_CHANGED",
            )
            os.replace(temporary, config_path)
            parent = os.open(config_path.parent, os.O_RDONLY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return config
    finally:
        os.close(fd)


def ensure_history(
    settings, day, out, clock=lambda: dt.datetime.now(dt.UTC), *, results_runner=None
):
    """Return UNCHANGED/READY/NOT_READY; a refusal never mutates the deployment."""
    target = day if type(day) is dt.date else dt.date.fromisoformat(str(day))
    sent = 0
    try:
        (
            owner,
            config_path,
            policy_path,
            artifacts,
            config,
            manifest,
            calendar,
            required,
            missing,
        ) = _context(settings, target)
        if not missing:
            return {
                "status": "UNCHANGED",
                "reason": None,
                "through": config["history_watermark"]["verified_through"],
                "history_days": config["history_watermark"]["history_days"],
                "requests_sent": 0,
                "config_changed": False,
            }
        now = instant(clock)
        require(now.astimezone(JST).date() == target, "HISTORY_CURRENT_DAY_REQUIRED")
        require(
            now.astimezone(JST).time().replace(tzinfo=None) < dt.time(9),
            "HISTORY_UPDATE_AFTER_0900",
        )
        require(
            target.isoformat() not in config.get("morning_inputs", {})
            and target.isoformat() not in config.get("workout_inputs", {}),
            "HISTORY_CURRENT_DAY_ALREADY_SEALED",
        )
        base_bytes = config_path.read_bytes()
        require(read(config_path) == config, "HISTORY_CONFIG_CONCURRENTLY_CHANGED")
        out = Path(out).absolute()
        require(out.is_relative_to(artifacts), "HISTORY_OUTPUT_SCOPE_INVALID")
        store = ArtifactStore(out / (now.strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:8]))
        entries, bundles = {}, []
        for previous in missing:
            entry, bundle = _entry(settings, config, previous)
            entries[previous] = entry
            bundles.append(bundle)
        pages = _pages(owner, missing)
        present = _page_venues(pages)
        calls = 0
        for previous in missing:
            for venue in calendar["venues_by_day"][previous.isoformat()]:
                if (previous, venue) in present:
                    continue
                require(calls < 3, "HISTORY_SETTLEMENT_CALL_BUDGET_EXHAUSTED")
                rows = entries[previous]["native_rows"]
                races = sorted(
                    {
                        r["race_id"]
                        for r in rows
                        if r["race_id"][4:6] == venue and r.get("track_type") != "障害"
                    }
                )
                require(races, "HISTORY_NO_REGISTERED_RESULT_TARGET")
                require(
                    instant(clock).astimezone(JST).date() == target
                    and instant(clock).astimezone(JST).time().replace(tzinfo=None) < dt.time(8, 50),
                    "HISTORY_RESULT_CAPTURE_WINDOW_EXPIRED",
                )
                runner = results_runner or (
                    lambda d, r, o, c: _native_results(settings, d, r, o, c)
                )
                result = runner(
                    previous,
                    races[0],
                    store.path(f"settlement/{previous}/{venue}"),
                    clock,
                )
                calls += 1
                sent += result.get("requests_sent", 0)
                if result.get("status") != "NATIVE_RESULTS_COMMITTED":
                    if "FetchRefused" in result.get("reasons", []):
                        raise HistoryNotReady("HISTORY_OFFICIAL_SOURCE_REFUSED")
                    if result.get("business_write_state") == "COMMIT_NOT_CONFIRMED":
                        raise HistoryNotReady("HISTORY_SETTLEMENT_COMMIT_UNCONFIRMED")
                    raise HistoryNotReady("HISTORY_OFFICIAL_RESULTS_NOT_READY")
        pages = _pages(owner, missing)
        require(
            _page_venues(pages)
            == {(d, v) for d in missing for v in calendar["venues_by_day"][d.isoformat()]},
            "HISTORY_OFFICIAL_RAW_INCOMPLETE",
        )
        raw = pd.read_parquet(config["history_raw_path"])
        require(
            native_frame_sha(raw) == manifest["raw_rows_sha"],
            "HISTORY_BASE_SEMANTIC_SHA_CHANGED",
        )
        result = rolling.extend_rolling_history(
            raw,
            bundles,
            pages,
            required_days=missing,
            through=missing[-1],
            base_through=config["history_watermark"]["through"],
            calendar=calendar,
            build_features=False,
        )
        require(
            native_frame_sha(result.raw_rows.iloc[: len(raw)]) == manifest["raw_rows_sha"],
            "HISTORY_ORIGINAL_ROWS_CHANGED",
        )
        watermark = merge_watermark(config["history_watermark"], result.audit, required)
        watermark.update(
            base_receipt_file_sha=config["history_manifest_file_sha"],
            calendar_receipt_file_sha=config["official_calendar_file_sha"],
        )
        changes = _publish_history(store, result, watermark, config, result.audit)
        require(
            instant(clock).astimezone(JST).date() == target
            and instant(clock).astimezone(JST).time().replace(tzinfo=None) < dt.time(9),
            "HISTORY_UPDATE_AFTER_0900",
        )
        _register(config_path, base_bytes, changes, target, policy_path)
        return {
            "status": "READY",
            "reason": None,
            "through": missing[-1].isoformat(),
            "history_days": watermark["history_days"],
            "requests_sent": sent,
            "config_changed": True,
            "history_manifest_path": changes["history_manifest_path"],
            "settlement_calls": calls,
        }
    except Exception as error:
        reason = str(error) if isinstance(error, HistoryNotReady) else "HISTORY_ADVANCEMENT_FAILED"
        require(
            re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", reason) is not None,
            "HISTORY_INVALID_ERROR_CODE",
        )
        return {
            "status": "NOT_READY",
            "reason": reason,
            "reasons": [reason],
            "requests_sent": sent,
            "config_changed": False,
            "retryable": reason
            not in {
                "HISTORY_OFFICIAL_SOURCE_REFUSED",
                "HISTORY_SETTLEMENT_COMMIT_UNCONFIRMED",
            },
        }
