"""Explicit native-source runtime for manual and ordinary race refreshes.

Default invocation writes a plan only. No legacy prediction, identity map, horse
attribute feature read, decision quote, purchase, or main-head cache is invoked.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import datetime as dt
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import signal
import threading
import time
import uuid

import pandas as pd
from sqlalchemy import delete, func, select, text

from horseracing_db.models.core import Jockey, Race, RaceHorse, RaceResult
from horseracing_db.models.market_ev import MarketEvPrediction
from horseracing_db.models.provenance import (
    RaceFieldProvenance,
    RaceHorseFieldProvenance,
)
from horseracing_eval.source_exclusive180 import MODEL_VERSIONS, validate_activation
from horseracing_live.source_exclusive180 import (
    build_native_live_projection,
    validate_native_live_projection,
)
from horseracing_live.source_exclusive180_seal import (
    FAST_FRAME_CODEC,
    fast_frame_sha,
    fast_seal_runtime,
)
from horseracing_scrape.jra.fetch import CaptureWindowRefused
from horseracing_training.jrdb_feature_cycle179.records import (
    canonical_json,
    identity_sha,
)
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.dataset import (
    NativeDataset,
    native_frame_sha,
)
from horseracing_training.source_exclusive180.production import (
    SK_TIME_BLEND_POLICY,
    load_native_production,
    predict_native,
)

from . import manual as M
from .entries import decode_native_entries, write_native_entries
from .official import OfficialCollector, make_official_fetcher
from .reasons import PUBLIC_REASON_CODES
from .official import _field as validate_entry_scope

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_CONFIG = ROOT / "config/source-exclusive-model180.json"
ACTIONS = ("entries", "quote", "refresh", "results")
ALLOWED = {"jrdb", "jra_official"}
CAPTURE_WAIT_LIMIT_SECONDS = 120.0
RACE_NOT_READY_CODES = frozenset(
    {
        "OFFICIAL_DATE_NOT_PUBLISHED",
        "OFFICIAL_RACE_NOT_PUBLISHED",
        "OFFICIAL_RACE_BLOCK_NOT_UNIQUE",
        "OFFICIAL_PAGE_PARSE_FAILED",
        "OFFICIAL_HEADER_NOT_COMPLETE",
        "OFFICIAL_CURRENT_TRACK_STATUS_MISSING",
        "OFFICIAL_LIVE_QUOTE_NOT_UNIQUE",
        "OFFICIAL_CURRENT_PRICE_REQUIRED",
        "OFFICIAL_CANCELLATION_SNAPSHOTS_DIFFER",
        "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
        "OFFICIAL_LIVE_RACE_ALREADY_STARTED",
        "OFFICIAL_HEADER_OR_STATUS_PROOF_MISSING",
        "LIVE_ODDS_PROOF_MISSING",
        "LIVE_ODDS_VALUE_INVALID",
        "LIVE_QUOTE_TIME_INVALID",
        "CURRENT_RACE_ALREADY_STARTED",
        "NO_ACTIVE_NATIVE_ENTRIES",
        "OFFICIAL_HEADER_VALUE_INVALID",
        "NATIVE_LIVE_QUOTE_EXPIRED",
        "NATIVE_CURRENT_FIELD_NOT_QUALIFIED",
        "NATIVE_PREDICTION_OUTSIDE_RACE_WINDOW",
        "NATIVE_CURRENT_RACE_NOT_INGESTED",
        "NATIVE_RUNTIME_RESULTS_ALREADY_EXIST",
        "NATIVE_RUNTIME_RACE_STATUS_NOT_PENDING",
        "NATIVE_RUNTIME_QUOTE_EXPIRED",
        "NATIVE_RUNTIME_WRITE_AFTER_POST",
        "NATIVE_EARLY_SK_BLEND_REQUIRED",
        "NATIVE_EARLY_SK_WINDOW_ELAPSED",
        "NATIVE_RUNTIME_NEWER_DATABASE_QUOTE_EXISTS",
        "NATIVE_RUNTIME_NEWER_DATABASE_HEADER_EXISTS",
        "NATIVE_RUNTIME_CANCELLATION_REVERSAL_REFUSED",
        "NATIVE_RUNTIME_ACTIVE_FIELD_DIFFERS",
        "NATIVE_RUNTIME_WHOLE_FIELD_DIFFERS",
        "SOURCE_NEWER_NATIVE_COMPUTE_EXISTS",
        "SETTLEMENT_WIN_PAYOUT_NOT_COMPLETE",
        "SETTLEMENT_RESULT_PAYOUT_PAIR_REQUIRED",
        "SETTLEMENT_EXISTING_OR_PARTIAL_RESULTS_REFUSED",
        "SETTLEMENT_EXISTING_FACTS_DIFFER",
        "SETTLEMENT_EXISTING_LAP_PROOF_MISSING",
        "SETTLEMENT_EXISTING_LAPS_DIFFER",
        "SETTLEMENT_CORNER_VALUES_INVALID",
        "SETTLEMENT_BODY_WEIGHT_INVALID",
        "SETTLEMENT_JOCKEY_NAME_INVALID",
        "SETTLEMENT_JOCKEY_WEIGHT_INVALID",
        "SETTLEMENT_LAST3F_INVALID",
        "SETTLEMENT_LAPS_INVALID",
        "SETTLEMENT_LAP_FIELD_INCOMPLETE",
        "SETTLEMENT_PACE_INVALID",
        "SETTLEMENT_ORPHANED_RESULT_PROOF_REFUSED",
        "SETTLEMENT_NATIVE_RACE_MISSING",
        "SETTLEMENT_DATABASE_FIELD_DIFFERS",
        "SETTLEMENT_CANCELLATION_REVERSAL_REFUSED",
    }
)


class ServiceNotReady(ValueError):
    pass


class NativeRuntimeDeadline(BaseException):
    """Fatal across race refusals and database transaction/savepoint scopes."""


@contextmanager
def runtime_deadline(*, send, day_scope):
    if not send:
        yield
        return
    require(
        all(
            hasattr(signal, name)
            for name in (
                "SIGALRM",
                "ITIMER_REAL",
                "getitimer",
                "getsignal",
                "signal",
                "alarm",
            )
        )
        and threading.current_thread() is threading.main_thread(),
        "NATIVE_SELF_DEADLINE_UNSUPPORTED",
    )
    require(
        signal.getitimer(signal.ITIMER_REAL)[0] == 0,
        "NATIVE_SELF_DEADLINE_ALREADY_ACTIVE",
    )
    previous = signal.getsignal(signal.SIGALRM)

    def expired(_number, _frame):
        raise NativeRuntimeDeadline()

    try:
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(3590 if day_scope else 590)
    except (ValueError, OSError, RuntimeError):
        try:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        except (ValueError, OSError, RuntimeError):
            pass
        raise ServiceNotReady("NATIVE_SELF_DEADLINE_UNSUPPORTED") from None
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def require(value, reason):
    if not value:
        raise ServiceNotReady(reason)


def safe_reason(error, *, extra_types=()):
    if isinstance(error, CaptureWindowRefused):
        return "NATIVE_CAPTURE_WINDOW_ACTIVE"
    from horseracing_eval.source_exclusive180 import SourceNotReady
    from horseracing_eval.source_calendar180 import CalendarNotReady
    from horseracing_live.source_exclusive180 import ProjectionNotReady
    from horseracing_training.source_exclusive180.production import NativeUnavailable
    from .entries import EntryNotReady
    from .entries_collect import EntryCollectionNotReady
    from .morning import MorningNotReady
    from .official import OfficialNotReady
    from .settlement import SettlementNotReady

    types = (
        ServiceNotReady,
        M.NotReady,
        SourceNotReady,
        CalendarNotReady,
        ProjectionNotReady,
        NativeUnavailable,
        EntryNotReady,
        EntryCollectionNotReady,
        MorningNotReady,
        OfficialNotReady,
        SettlementNotReady,
        *extra_types,
    )
    value = str(error)
    return (
        value if isinstance(error, types) and value in PUBLIC_REASON_CODES else type(error).__name__
    )


def race_not_ready(error):
    if isinstance(error, CaptureWindowRefused):
        return True
    from horseracing_live.source_exclusive180 import ProjectionNotReady
    from horseracing_training.source_exclusive180.production import NativeUnavailable
    from .official import OfficialNotReady
    from .settlement import SettlementNotReady

    return (
        isinstance(
            error,
            (
                ServiceNotReady,
                OfficialNotReady,
                ProjectionNotReady,
                NativeUnavailable,
                SettlementNotReady,
            ),
        )
        and safe_reason(error) in RACE_NOT_READY_CODES
    )


def _read(path, expected=None, *, return_bytes=False):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "PINNED_RUNTIME_FILE_REQUIRED",
    )
    raw = path.read_bytes()
    require(
        expected is None or hashlib.sha256(raw).hexdigest() == expected,
        "RUNTIME_FILE_SHA_DIFFERS",
    )
    try:
        value = json.loads(raw)
    except ValueError:
        raise ServiceNotReady("RUNTIME_JSON_INVALID") from None
    require(isinstance(value, dict), "RUNTIME_JSON_OBJECT_REQUIRED")
    return (value, raw) if return_bytes else value


# Spec 206 phase 1. ``None`` (the default) re-proves the history in full on every load. A resident
# process opts in: the full proof then runs once per (file, seal, frame) and later loads still
# re-read the file and re-check its file sha and its fast frame sha, so nothing loaded is shared.
_HISTORY_PROOFS: dict | None = None
HISTORY_PROOF_COUNTS = {"full": 0, "memo": 0}


def enable_history_proof_memo():
    global _HISTORY_PROOFS
    if _HISTORY_PROOFS is None:
        _HISTORY_PROOFS = {}


def _prove_history_rows(raw, key, expected):
    """``native_frame_sha`` is a pure function of the frame; ``key`` binds the frame by fast sha."""
    if _HISTORY_PROOFS is not None and _HISTORY_PROOFS.get(key) is True:
        HISTORY_PROOF_COUNTS["memo"] += 1
        return
    require(native_frame_sha(raw) == expected[0] == expected[1], "NATIVE_HISTORY_SEMANTIC_SHA_DIFFERS")
    HISTORY_PROOF_COUNTS["full"] += 1
    if _HISTORY_PROOFS is not None:
        if len(_HISTORY_PROOFS) >= 4:
            _HISTORY_PROOFS.clear()
        _HISTORY_PROOFS[key] = True


def load_runtime(config_path, *, day, policy, clock=lambda: dt.datetime.now(dt.UTC)):
    """No database connection or HTTP: all deployment inputs are explicit pinned files."""
    require(Path(config_path).is_file(), "NATIVE_MODEL_ACTIVATION_NOT_INSTALLED")
    config, config_bytes = _read(config_path, return_bytes=True)
    require(config.get("status") == "ACTIVE", "NATIVE_MODEL_NOT_ACTIVE")
    require(
        all(
            isinstance(config.get(k), str) and re.fullmatch(r"[a-f0-9]{64}", config[k])
            for k in (
                "registration_file_sha",
                "quality_file_sha",
                "history_manifest_file_sha",
                "history_raw_file_sha",
                "history_raw_rows_sha",
            )
        ),
        "RUNTIME_EXPLICIT_FILE_PINS_REQUIRED",
    )
    quality = _read(config.get("quality_path", ""), config.get("quality_file_sha"))
    validate_activation(
        config,
        policy=policy,
        quality=quality,
        quality_file_sha=config.get("quality_file_sha"),
        day=day,
    )
    manifest = _read(
        config.get("history_manifest_path", ""), config.get("history_manifest_file_sha")
    )
    require(
        manifest.get("status") == "DATA_READY"
        and manifest.get("source_contract_version") == VERSION
        and manifest.get("source_contract_sha") == CONTRACT_SHA
        and manifest.get("identity_bytes_verified") is True
        and manifest.get("legacy_id_fallback") is False,
        "NATIVE_HISTORY_MANIFEST_NOT_READY",
    )
    raw_path = Path(config.get("history_raw_path", "")).absolute()
    require(
        raw_path.is_file()
        and not any(p.is_symlink() for p in (raw_path, *raw_path.parents))
        and M.file_sha(raw_path) == config.get("history_raw_file_sha"),
        "NATIVE_HISTORY_FILE_CHANGED",
    )
    raw = pd.read_parquet(raw_path)
    raw_fast_sha = fast_frame_sha(raw)
    _prove_history_rows(
        raw,
        (
            str(raw_path),
            config["history_raw_file_sha"],
            config["history_raw_rows_sha"],
            manifest.get("raw_rows_sha"),
            raw_fast_sha,
            FAST_FRAME_CODEC,
            canonical_json(fast_seal_runtime()),
        ),
        (manifest.get("raw_rows_sha"), config.get("history_raw_rows_sha")),
    )
    require(
        isinstance(config.get("history_fast_seal_path"), str)
        and isinstance(config.get("history_fast_seal_file_sha"), str),
        "NATIVE_FAST_HISTORY_SEAL_NOT_REGISTERED",
    )
    fast = _read(config["history_fast_seal_path"], config["history_fast_seal_file_sha"])
    require(
        fast.get("source_contract_version") == VERSION
        and fast.get("source_contract_sha") == CONTRACT_SHA
        and fast.get("raw_rows_sha") == config["history_raw_rows_sha"]
        and fast.get("frame_sha_codec") == FAST_FRAME_CODEC
        and fast.get("frame_sha_runtime") == fast_seal_runtime()
        and fast.get("fast_frame_sha") == raw_fast_sha,
        "NATIVE_FAST_HISTORY_SEAL_DIFFERS",
    )
    manifest = {
        **manifest,
        **{k: fast[k] for k in ("fast_frame_sha", "frame_sha_codec", "frame_sha_runtime")},
    }
    history = NativeDataset(raw, pd.DataFrame(), pd.DataFrame(), manifest)
    metadata = config.get("entry_receipts", {}).get(day.isoformat(), {})
    require(
        set(metadata) >= {"path", "file_sha", "semantic_sha"},
        "NATIVE_ENTRY_RECEIPT_NOT_REGISTERED",
    )
    entry = _read(metadata["path"], metadata["file_sha"])
    require(identity_sha(entry) == metadata["semantic_sha"], "NATIVE_ENTRY_RECEIPT_CHANGED")
    production = load_native_production(
        config["registration_path"],
        expected_registration_file_sha=config["registration_file_sha"],
        quality_path=config["quality_path"],
        expected_quality_file_sha=config["quality_file_sha"],
        activation=config,
        expected_activation_sha=identity_sha(config),
    )
    runtime = {
        "config": config,
        "config_bytes": config_bytes,
        "config_path": str(Path(config_path).absolute()),
        "config_file_sha": hashlib.sha256(config_bytes).hexdigest(),
        "history": history,
        "entry": entry,
        "entry_sha": metadata["semantic_sha"],
        "production": production,
    }
    metadata = config.get("morning_inputs", {}).get(day.isoformat())
    runtime.update(
        additions=None,
        morning_input_status="UNAVAILABLE",
        morning_input_reason="NO_REGISTERED_MORNING_INPUT",
    )
    if metadata is not None:
        from .morning import MorningNotReady, load_native_morning

        try:
            runtime["additions"] = load_native_morning(
                metadata,
                history=history,
                entry_receipt=entry,
                expected_entry_receipt_sha=runtime["entry_sha"],
                expected_history_sha=config["history_raw_rows_sha"],
                activation=config,
                expected_history_fast_sha=history.audit.get("fast_frame_sha"),
                clock=clock,
            )
            runtime.update(morning_input_status="VERIFIED", morning_input_reason=None)
        except MorningNotReady as error:
            runtime["morning_input_reason"] = safe_reason(error)
    if config.get("jrdb112_adoption") is not None and runtime["additions"] is not None:
        from scripts.jrdb_production183.morning import load_workout

        workout_meta = config.get("workout_inputs", {}).get(day.isoformat())
        if workout_meta is not None:
            try:
                runtime["additions"]["workout"] = load_workout(
                    workout_meta,
                    entry_receipt=entry,
                    expected_entry_receipt_sha=runtime["entry_sha"],
                    activation=config,
                    clock=clock,
                )
                runtime["workout_input_status"] = "VERIFIED"
            except (ValueError, TypeError, KeyError, OSError):
                runtime["workout_input_status"] = "UNAVAILABLE"
    if config.get("jrdb_b50_adoption") is not None and runtime["additions"] is not None:
        from scripts.jrdb_production187.past import load_past

        past_meta = config.get("past_inputs", {}).get(day.isoformat())
        runtime["past_input_status"] = "UNAVAILABLE"
        if past_meta is not None:
            try:
                runtime["additions"]["past"] = load_past(
                    past_meta, history, entry, config, clock=clock
                )
                runtime["past_input_status"] = "VERIFIED"
            except (ValueError, TypeError, KeyError, OSError):
                runtime["past_input_status"] = "UNAVAILABLE"
    if config.get("jrdb_clr_adoption") is not None and runtime["additions"] is not None:
        from scripts.jrdb_production191.relative import load_relative

        relative_meta = config.get("relative_inputs", {}).get(day.isoformat())
        runtime["relative_input_status"] = "UNAVAILABLE"
        if relative_meta is not None:
            try:
                runtime["additions"]["relative"] = load_relative(
                    relative_meta,
                    history=history,
                    entry_receipt=entry,
                    activation=config,
                    current_rows=None,
                    clock=clock,
                )
                runtime["relative_input_status"] = "VERIFIED"
            except (ValueError, TypeError, KeyError, OSError):
                runtime["relative_input_status"] = "UNAVAILABLE"
    if config.get("jrdb_sk_adoption") is not None and runtime.get("relative_input_status") == "VERIFIED":
        from horseracing_eval.jrdb_production201 import validate_adoption as validate_sk
        from scripts.jrdb_production201.sources import load_inputs as load_sk_inputs

        runtime["sk_input_status"] = "UNAVAILABLE"
        if validate_sk(config, day=day) is not None:
            try:
                runtime["additions"]["sk"] = load_sk_inputs(config, runtime["additions"]["relative"], clock=clock)
                runtime["sk_input_status"] = "VERIFIED"
            except (ValueError, TypeError, KeyError, OSError):
                pass
    return runtime


def load_entry_runtime(config_path, *, day):
    """Settlement needs pinned native identities, without prediction quality or history."""
    require(Path(config_path).is_file(), "NATIVE_MODEL_ACTIVATION_NOT_INSTALLED")
    config, config_bytes = _read(config_path, return_bytes=True)
    require(
        config.get("source_contract_version") == VERSION
        and config.get("source_contract_sha") == CONTRACT_SHA
        and config.get("legacy_model_fallback_allowed") is False,
        "NATIVE_ENTRY_DEPLOYMENT_CONTRACT_REQUIRED",
    )
    metadata = config.get("entry_receipts", {}).get(day.isoformat(), {})
    require(
        set(metadata) >= {"path", "file_sha", "semantic_sha"},
        "NATIVE_ENTRY_RECEIPT_NOT_REGISTERED",
    )
    entry = _read(metadata["path"], metadata["file_sha"])
    require(identity_sha(entry) == metadata["semantic_sha"], "NATIVE_ENTRY_RECEIPT_CHANGED")
    ids = sorted({r["race_id"] for r in entry.get("native_rows", [])})
    validate_entry_scope(entry, metadata["semantic_sha"], day, ids)
    require(
        all(
            r["race_date"] == day.isoformat() and r["race_id"].startswith(str(day.year))
            for r in entry["native_rows"]
        ),
        "NATIVE_ENTRY_DAY_SCOPE_DIFFERS",
    )
    return {
        "config": config,
        "config_path": str(Path(config_path).absolute()),
        "config_file_sha": hashlib.sha256(config_bytes).hexdigest(),
        "entry": entry,
        "entry_sha": metadata["semantic_sha"],
    }


def adopted_official_rows(projection, official_receipts):
    """Recover only the exact per-column official values adopted by the projection."""
    validate_native_live_projection(projection)
    pinned = {identity_sha(r): r for r in official_receipts}
    require(
        set(pinned) == set(projection.audit["official_receipt_shas"]),
        "OFFICIAL_RUNTIME_RECEIPT_SET_DIFFERS",
    )
    result = {}
    for proof in projection.field_evidence.to_dict("records"):
        key = (proof["race_id"], proof["horse_id"], int(proof["horse_number"]))
        row = result.setdefault(key, {})
        if proof["source"] != "jra_official":
            continue
        receipt = pinned.get(proof["receipt_sha"])
        require(
            receipt is not None and receipt["body_sha256"] == proof["body_sha256"],
            "OFFICIAL_ADOPTED_PROOF_DIFFERS",
        )
        matching = [
            r for r in receipt["rows"] if r["horse_id"] == key[1] and r["horse_number"] == key[2]
        ]
        require(
            len(matching) == 1 and proof["column"] in matching[0]["values"],
            "OFFICIAL_ADOPTED_COLUMN_MISSING",
        )
        row[proof["column"]] = (
            matching[0]["values"][proof["column"]],
            proof["observed_at"],
            proof.get("official_at"),
        )
        if proof["column"] == "jockey_id":
            row["jockey_change"] = receipt["jockey_changes"][str(key[2])]
    return result


def _provenance(session, model, keys, observed, official=None):
    row = session.get(model, keys)
    if row is None:
        row = model(**keys)
        session.add(row)
    previous = row.observed_at
    if previous is not None and previous.tzinfo is None:
        previous = previous.replace(tzinfo=M.JST)
    row.source, row.observed_at, row.ingestion_job_id = (
        "jra_official",
        max(previous, observed) if previous else observed,
        None,
    )
    if model is RaceFieldProvenance:
        row.official_at = official


def persist_native_refresh(
    session,
    *,
    projection,
    prediction,
    official_receipts,
    run_id,
    receipt_path,
    receipt_file_sha,
    model_version,
    computed_at,
    clock,
    minimum_seconds_to_post=0,
):
    """Update current official fields and this native EV series in one caller transaction."""
    validate_native_live_projection(projection)
    require(callable(clock), "NATIVE_RUNTIME_CLOCK_REQUIRED")
    receipt = _read(receipt_path, receipt_file_sha)
    require(
        receipt.get("status") == "PREPARED"
        and receipt.get("run_id") == str(run_id)
        and receipt.get("model_version") == model_version
        and receipt.get("prediction_audit") == prediction.audit
        and receipt.get("receipt_sha")
        == identity_sha({k: v for k, v in receipt.items() if k != "receipt_sha"})
        and dt.datetime.fromisoformat(receipt["computed_at"]) == computed_at,
        "NATIVE_PREPARED_RECEIPT_BINDING_DIFFERS",
    )
    require(
        model_version == MODEL_VERSIONS.get(prediction.audit.get("head")),
        "NATIVE_MODEL_VERSION_DIFFERS",
    )
    require(
        prediction.audit.get("projection_sha") == projection.audit["projection_sha"]
        and prediction.audit.get("prediction_rows_sha") == native_frame_sha(prediction.frame)
        and prediction.audit.get("legacy_model_fallback") is False,
        "NATIVE_PREDICTION_BINDING_DIFFERS",
    )
    require(
        not session.new and not session.dirty and not session.deleted,
        "CLEAN_RUNTIME_SESSION_REQUIRED",
    )
    adopted = adopted_official_rows(projection, official_receipts)
    race_ids = sorted({k[0] for k in adopted})
    require(len(race_ids) == 1, "ONE_RUNTIME_RACE_REQUIRED")
    rid = race_ids[0]
    race = session.scalar(select(Race).where(Race.race_id == rid).with_for_update())
    require(
        race is not None and race.race_date.isoformat() == projection.audit["day"],
        "NATIVE_RUNTIME_RACE_MISSING",
    )
    entries = list(
        session.scalars(select(RaceHorse).where(RaceHorse.race_id == rid).with_for_update())
    )

    def db_time(value):
        return value if value.tzinfo else value.replace(tzinfo=M.JST)

    require(computed_at.tzinfo is not None, "NATIVE_RUNTIME_COMPUTED_TIME_INVALID")
    newest = session.scalar(
        select(func.max(MarketEvPrediction.computed_at)).where(
            MarketEvPrediction.race_id == rid,
            MarketEvPrediction.model_version.in_(list(MODEL_VERSIONS.values())),
        )
    )
    require(
        newest is None or db_time(newest) <= computed_at,
        "SOURCE_NEWER_NATIVE_COMPUTE_EXISTS",
    )
    require(
        race.race_status in {None, "scheduled"},
        "NATIVE_RUNTIME_RACE_STATUS_NOT_PENDING",
    )
    require(
        session.scalar(select(RaceResult.race_id).where(RaceResult.race_id == rid).limit(1))
        is None,
        "NATIVE_RUNTIME_RESULTS_ALREADY_EXIST",
    )
    require(
        {(e.race_id, e.horse_id, e.horse_number) for e in entries} == set(adopted),
        "NATIVE_RUNTIME_WHOLE_FIELD_DIFFERS",
    )
    race_proofs = list(
        session.scalars(select(RaceFieldProvenance).where(RaceFieldProvenance.race_id == rid))
    )
    horse_proofs = list(
        session.scalars(
            select(RaceHorseFieldProvenance).where(RaceHorseFieldProvenance.race_id == rid)
        )
    )
    require(
        all(p.source in ALLOWED for p in (*race_proofs, *horse_proofs)),
        "NATIVE_RUNTIME_LEGACY_SOURCE_REFUSED",
    )

    incoming_quote = max(v["odds"][1] for v in adopted.values() if "odds" in v)
    require(
        race.win_odds_observed_at is None or db_time(race.win_odds_observed_at) <= incoming_quote,
        "NATIVE_RUNTIME_NEWER_DATABASE_QUOTE_EXISTS",
    )
    post_value, post_observed, _ = next(iter(adopted.values()))["post_time"]
    post_proof = next((p for p in race_proofs if p.field_group == "post_time"), None)
    has_newer_post = post_proof is not None and db_time(post_proof.observed_at) > post_observed
    require(
        not has_newer_post
        or (
            post_proof.source == "jra_official"
            and race.post_time is not None
            and db_time(race.post_time) == dt.datetime.fromisoformat(post_value)
        ),
        "NATIVE_RUNTIME_NEWER_DATABASE_HEADER_EXISTS",
    )
    ep = {(p.horse_id, p.field_group): p for p in horse_proofs}
    projected_jockeys = {
        (row.race_id, row.horse_id, row.horse_number): row.jockey_id
        for row in projection.current_rows.itertuples()
    }
    for e in entries:
        require(
            (e.horse_id, "entry_static") in ep and ep[e.horse_id, "entry_static"].source == "jrdb",
            "NATIVE_RUNTIME_ENTRY_PROOF_REQUIRED",
        )
        for kind, value in (("jockey", e.jockey_id), ("trainer", e.trainer_id)):
            require(
                value is None or re.fullmatch(rf"jrdb:{kind}:[0-9]{{5}}", str(value)),
                "NATIVE_RUNTIME_PERSON_NOT_NATIVE",
            )
        key = (rid, e.horse_id, e.horse_number)
        changes = adopted[key]
        prior = ep.get((e.horse_id, "jockey"))
        has_official_jockey = prior is not None and prior.source == "jra_official"
        if "jockey_id" in changes:
            new_id, observed, _ = changes["jockey_id"]
            require(
                e.jockey_id in {new_id, changes["jockey_change"]["previous_jockey_id"]}
                or (has_official_jockey and db_time(prior.observed_at) < observed),
                "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
            )
            require(
                not has_official_jockey
                or db_time(prior.observed_at) < observed
                or (
                    e.jockey_id == new_id
                    and e.jockey_weight == Decimal(str(changes["jockey_weight"][0]))
                ),
                "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
            )
        elif key in projected_jockeys and has_official_jockey:
            require(
                e.jockey_id == projected_jockeys[key],
                "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
            )
    values = prediction.frame.sort_values("horse_number")
    require(set(values.race_id) == {rid}, "NATIVE_PREDICTION_RACE_DIFFERS")
    active = {(rid, e.horse_id, e.horse_number) for e in values.itertuples()}
    expected = {
        key for key, row in adopted.items() if row.get("entry_status", (None,))[0] == "started"
    }
    require(
        active == expected and len(values) == len(active),
        "NATIVE_RUNTIME_ACTIVE_FIELD_DIFFERS",
    )

    observations = pd.to_datetime(projection.current_rows.horse_row_updated_at, utc=True)
    require(
        observations.notna().all() and observations.le(computed_at).all(),
        "LIVE_QUOTE_TIME_INVALID",
    )

    def check_write_window():
        now = clock()
        require(
            computed_at.tzinfo is not None
            and now.tzinfo is not None
            and computed_at <= now
            and all(
                now < dt.datetime.fromisoformat(p) for p in projection.audit["post_times"].values()
            ),
            "NATIVE_RUNTIME_WRITE_AFTER_POST",
        )
        if minimum_seconds_to_post:
            require(
                all(
                    (dt.datetime.fromisoformat(p) - now).total_seconds() > minimum_seconds_to_post
                    for p in projection.audit["post_times"].values()
                ),
                "NATIVE_EARLY_SK_WINDOW_ELAPSED",
            )

    check_write_window()
    with session.begin_nested():
        first = adopted[next(iter(adopted))]
        for column in (
            "post_time",
            "going",
            "weather",
            "distance",
            "track_type",
            "race_class",
            "grade",
            "prize_money",
        ):
            # A concurrent observation of the same official post leaves its DB proof intact.
            if column not in first or (column == "post_time" and has_newer_post):
                continue
            value, observed, _ = first[column]
            setattr(
                race,
                column,
                dt.datetime.fromisoformat(value) if column == "post_time" else value,
            )
            _provenance(
                session,
                RaceFieldProvenance,
                {
                    "race_id": rid,
                    "field_group": "post_time" if column == "post_time" else "race_static",
                },
                observed,
            )
        for entry in entries:
            row = adopted[rid, entry.horse_id, entry.horse_number]
            status, observed, _ = row["entry_status"]
            require(
                not (entry.entry_status in {"cancelled", "excluded"} and status == "started"),
                "NATIVE_RUNTIME_CANCELLATION_REVERSAL_REFUSED",
            )
            entry.entry_status = status
            _provenance(
                session,
                RaceHorseFieldProvenance,
                {
                    "race_id": rid,
                    "horse_id": entry.horse_id,
                    "field_group": "entry_status",
                },
                observed,
            )
            if "odds" in row:
                entry.odds, observed, official = row["odds"]
                race.win_odds_observed_at, race.win_odds_official_at = (
                    observed,
                    official,
                )
                _provenance(
                    session,
                    RaceFieldProvenance,
                    {"race_id": rid, "field_group": "win_odds"},
                    observed,
                    official,
                )
            if "weight" in row:
                entry.weight, observed, _ = row["weight"]
                entry.weight_diff = row.get("weight_diff", (None,))[0]
                _provenance(
                    session,
                    RaceHorseFieldProvenance,
                    {
                        "race_id": rid,
                        "horse_id": entry.horse_id,
                        "field_group": "body_weight",
                    },
                    observed,
                )
            if "jockey_weight" in row:
                entry.jockey_weight = row["jockey_weight"][0]
            if "jockey_id" in row:
                new_id, observed, _ = row["jockey_id"]
                if session.get(Jockey, new_id) is None:
                    session.add(
                        Jockey(jockey_id=new_id, jockey_name=row["jockey_change"]["jockey_name"])
                    )
                entry.jockey_id = new_id
                _provenance(
                    session,
                    RaceHorseFieldProvenance,
                    {"race_id": rid, "horse_id": entry.horse_id, "field_group": "jockey"},
                    observed,
                )
        session.execute(
            delete(MarketEvPrediction).where(
                MarketEvPrediction.race_id == rid,
                MarketEvPrediction.model_version == model_version,
            )
        )
        current = {(r.race_id, r.horse_id): r for r in projection.current_rows.itertuples()}
        for row in values.itertuples():
            require(
                0 < row.p_raw < 1 and row.odds >= 1,
                "NATIVE_RUNTIME_RAW_PROBABILITY_OUT_OF_RANGE",
            )
            odds_time = current[rid, row.horse_id].horse_row_updated_at
            probability, price = Decimal(str(row.p_raw)), Decimal(str(row.odds))
            session.add(
                MarketEvPrediction(
                    race_id=rid,
                    horse_id=row.horse_id,
                    horse_number=int(row.horse_number),
                    model_version=model_version,
                    win_prob=probability,
                    odds_used=price,
                    expected_return=probability * price,
                    odds_observed_at=odds_time,
                    result_pending_at_compute=True,
                    booster=str(receipt_path),
                    booster_sha256=receipt_file_sha,
                    logic_version="native180:" + prediction.audit["binding_sha"],
                    run_id=run_id,
                    computed_at=computed_at,
                )
            )
        check_write_window()
        session.flush()
        check_write_window()
    return {
        "race_rows": 1,
        "entry_rows": len(entries),
        "market_rows": len(values),
        "old_model_rows_written": 0,
        "main_prediction_rows_written": 0,
        "decision_rows_written": 0,
        "netkeiba_requests": 0,
        "full_training_and_prediction_migration_proven": False,
    }


@contextmanager
def bound_session(profile, *, read_only=False):
    """No environment/owner DSN fallback; writes use a PostgreSQL serializable transaction."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    engine = create_engine(profile.url, hide_parameters=True)
    try:
        with engine.connect().execution_options(isolation_level="SERIALIZABLE") as connection:
            with connection.begin():
                if read_only:
                    connection.execute(text("SET TRANSACTION READ ONLY"))
                require(
                    tuple(connection.execute(text("SELECT current_database(), current_user")).one())
                    == (profile.database, profile.role),
                    "RUNTIME_DATABASE_BINDING_DIFFERS",
                )
                with Session(bind=connection, expire_on_commit=False) as session:
                    with M.without_legacy_mapping_reads():
                        yield session
                        require(
                            not read_only
                            or not session.new
                            and not session.dirty
                            and not session.deleted,
                            "READ_ONLY_RUNTIME_MUTATION_REFUSED",
                        )
                        session.flush()
    finally:
        engine.dispose()


def _json_frame(frame):
    # Canonical artifact cells are finite scalars / null, never JSON NaN.
    records = []
    for row in frame.to_dict("records"):
        records.append(
            {
                column: None
                if pd.isna(value)
                else value.date().isoformat()
                if column == "race_date" and isinstance(value, (dt.datetime, pd.Timestamp))
                else value
                for column, value in row.items()
            }
        )
    return json.loads(canonical_json(records))


def prepare_compute_receipt(
    *,
    runtime,
    projection,
    prediction,
    official,
    run_id,
    policy_sha,
    model_config_snapshot_path=None,
    odds_capture=None,
):
    """Race-scoped immutable data read by the native API through the EV row."""
    model_version = MODEL_VERSIONS[prediction.audit["head"]]
    field = projection.current_rows[
        ["race_id", "horse_id", "horse_number", "odds", "horse_row_updated_at"]
    ].copy()
    field = field.rename(columns={"odds": "odds_used", "horse_row_updated_at": "odds_observed_at"})
    prices = prediction.frame.copy()
    prices["expected_return"] = prices.p_raw * prices.odds
    body = {
        "kind": "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1",
        "status": "PREPARED",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "run_id": str(run_id),
        "model_version": model_version,
        "race_id": projection.audit["race_ids"][0],
        "race_date": projection.audit["day"],
        "computed_at": prediction.audit["completed_at"],
        "policy_sha": policy_sha,
        "model_config_file_sha": runtime["config_file_sha"],
        "model_config_snapshot_path": str(model_config_snapshot_path)
        if model_config_snapshot_path is not None
        else None,
        "activation_sha": runtime["config"]["activation_sha"],
        "binding_sha": prediction.audit["binding_sha"],
        "entry_receipt_sha": runtime["entry_sha"],
        "official_receipts": official["receipts"],
        "official_receipt_shas": official["receipt_shas"],
        "projection_audit": projection.audit,
        "prediction_audit": prediction.audit,
        "field": _json_frame(field),
        "predictions": _json_frame(prices),
        "legacy_model_fallback": False,
        "probabilities_normalized": False,
        "old_model_rows_written": 0,
        "main_prediction_rows_written": 0,
        "decision_rows_written": 0,
    }
    if odds_capture is not None and odds_capture.get("status") == "CAPTURED":
        body["official_win_place_snapshot"] = odds_capture
    body["receipt_sha"] = identity_sha(body)
    return body


class RuntimeBackend:
    requests_sent = 0
    database_connected = False

    def __init__(
        self, *, clock=lambda: dt.datetime.now(dt.UTC), capture_clr=False, require_early_sk=False,
        quote_recorder=None, wait_for_capture=False,
    ):
        self.clock = clock
        self.capture_clr = capture_clr
        self.require_early_sk = require_early_sk
        self.quote_recorder = quote_recorder
        self.wait_for_capture = wait_for_capture
        self.odds_capture = None
        self.committed_prediction = None
        self._entries_cache = {}
        self._cache_policy_sha = None

    def load_runtime(self, config, day, policy):
        return load_runtime(config, day=day, policy=policy, clock=self.clock)

    def load_entry_runtime(self, config, day, policy):
        return load_entry_runtime(config, day=day)

    def verify_entry_rows(self, profile, day, receipt):
        expected = {
            (row["race_id"], row["horse_id"], row["horse_number"]) for row in receipt["native_rows"]
        }
        race_ids = {race_id for race_id, _, _ in expected}
        with bound_session(profile, read_only=True) as session:
            self.database_connected = True
            races = set(session.scalars(select(Race.race_id).where(Race.race_date == day)))
            entries = set(session.execute(
                select(RaceHorse.race_id, RaceHorse.horse_id, RaceHorse.horse_number)
                .where(RaceHorse.race_id.in_(race_ids))
            ))
            require(races == race_ids and entries == expected, "NATIVE_DAY_ENTRY_DATABASE_DIFFERS")

    def race_boundary(self, profile, runtime, day, race_id):
        posts = {r["post_time"] for r in runtime["entry"]["native_rows"] if r["race_id"] == race_id}
        require(len(posts) == 1, "NATIVE_RUNTIME_POST_TIME_NOT_UNIQUE")
        post = dt.datetime.fromisoformat(next(iter(posts)))
        require(
            post.tzinfo is not None and post.astimezone(M.JST).date() == day,
            "NATIVE_RUNTIME_POST_TIME_INVALID",
        )
        with bound_session(profile, read_only=True) as session:
            self.database_connected = True
            race = session.get(Race, race_id)
            require(
                race is not None and race.race_date == day,
                "NATIVE_CURRENT_RACE_NOT_INGESTED",
            )
            proof = session.get(RaceFieldProvenance, (race_id, "post_time"))
            if proof is not None and proof.source in ALLOWED and race.post_time is not None:
                post = race.post_time
        require(post.tzinfo is not None, "NATIVE_RUNTIME_POST_TIME_INVALID")
        return post

    def entries(
        self,
        profile,
        manifest,
        day,
        policy,
        write_profile,
        *,
        policy_path,
        expected_policy_sha,
        before_commit=None,
    ):
        def checked_policy():
            try:
                current, fingerprint = M.strict_policy(policy_path)
            except ValueError:
                raise ServiceNotReady("SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE") from None
            require(
                fingerprint == expected_policy_sha,
                "SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE",
            )
            return current

        checked_policy()
        require(
            manifest.get("source_contract_version") == VERSION
            and manifest.get("source_contract_sha") == CONTRACT_SHA
            and manifest.get("day") == day.isoformat()
            and manifest.get("decode_profile") == "jrdb_canonical",
            "APPROVED_ENTRY_MANIFEST_REQUIRED",
        )
        files = manifest.get("files", {})
        require(set(files) == {"BAC", "KYI", "UKC"}, "APPROVED_ENTRY_RAW_SET_REQUIRED")
        bundle = decode_native_entries(
            files={k: v["path"] for k, v in files.items()},
            approved_shas={k: v["sha256"] for k, v in files.items()},
            day=day,
        )
        observed = dt.datetime.fromisoformat(manifest["observed_at"])
        with bound_session(profile) as session:
            self.database_connected = True
            current_policy = checked_policy()
            receipt = write_native_entries(
                session,
                bundle,
                policy=current_policy,
                day=day,
                write_profile=write_profile,
                observed_at=observed,
                now=self.clock(),
                commit=False,
            )
            checked_policy()
            if before_commit is not None:
                session.flush()
                checked_policy()
                before_commit()
        receipt["status"] = "COMMITTED"
        receipt["source_policy_sha256"] = expected_policy_sha
        receipt["receipt_sha"] = identity_sha(receipt)
        return receipt

    def collect_entries(self, profile, policy_path, policy_sha, day, output, *, before_send=None):
        import httpx
        from horseracing_scrape.fetch import FetchRefused
        from horseracing_scrape.jrdb.errors import JrdbNotFound
        from horseracing_scrape.jrdb.fetch import (
            JrdbFetcher,
            credentials_from_env,
            TIMEOUT_S,
            USER_AGENT,
        )
        from .entries_collect import collect_entry_bundle

        with bound_session(profile, read_only=True):
            self.database_connected = True
        policy, fingerprint = M.strict_policy(policy_path)
        require(fingerprint == policy_sha, "SOURCE_POLICY_CHANGED_BEFORE_ENTRY_GET")
        gate = None
        log_scope = nullcontext()
        if before_send is None:
            credentials = credentials_from_env()
            interval = policy["jrdb_interval_seconds"]
        else:
            from horseracing_scrape.jrdb.request_gate import RequestGate
            from scripts.jrdb179_forward.capture import _credentials, _quiet_http_logs

            try:
                startup, env = _credentials(Path(policy_path), self.clock)
            except (ValueError, RuntimeError, OSError):
                raise ServiceNotReady("NATIVE_DAY_ENTRY_CREDENTIALS_UNAVAILABLE") from None
            credentials, interval = startup.credentials, startup.interval_s
            gate = RequestGate(
                ROOT / "artifacts/jrdb/control", policy_path, owner_root=ROOT, clock=self.clock,
                env=env,
            )
            log_scope = _quiet_http_logs()
        with log_scope, httpx.Client(
            follow_redirects=False,
            timeout=TIMEOUT_S,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            fetcher = JrdbFetcher(
                credentials=credentials,
                min_interval_s=interval,
                client=client,
                clock=self.clock,
                before_send=before_send,
                request_gate=gate,
            )
            try:
                return collect_entry_bundle(
                    day,
                    policy_path=policy_path,
                    expected_policy_sha=policy_sha,
                    fetcher=fetcher,
                    artifact_root=Path(output) / "entry-source",
                    clock=self.clock,
                )
            except JrdbNotFound:
                raise ServiceNotReady("ENTRY_SOURCE_NOT_PUBLISHED") from None
            except FetchRefused:
                raise ServiceNotReady("ENTRY_SOURCE_REQUEST_REFUSED") from None
            finally:
                self.requests_sent += fetcher.requests_sent

    def collect(
        self,
        profile,
        policy_path,
        policy_sha,
        runtime,
        day,
        race_id,
        *,
        settlement=False,
    ):
        import httpx
        from horseracing_scrape import robots_cache
        from horseracing_scrape.capture_window import active_hold
        from horseracing_scrape.jra.fetch import TIMEOUT_S, USER_AGENT
        from horseracing_scrape.jra.policy import validate_startup

        def guard():
            with bound_session(profile, read_only=True) as session:
                return active_hold(
                    session, now=self.clock(), path=Path(policy_path), interval_s=context.interval_s
                )

        def check_before_reserve(url):
            hold = guard()
            if hold is not None:
                raise CaptureWindowRefused(url, hold)

        context = validate_startup(
            policy_path=Path(policy_path),
            database_url=profile.url,
            before_reserve=check_before_reserve if self.wait_for_capture else None,
        )
        waited = 0.0

        def wait_for_capture(refusal):
            nonlocal waited
            remaining = CAPTURE_WAIT_LIMIT_SECONDS - waited
            if remaining <= 0:
                raise refusal
            hold_seconds = max(0.0, (refusal.detail.ends_at - self.clock()).total_seconds())
            delay = min(1.0, hold_seconds, remaining)
            time.sleep(delay)
            waited += delay

        def anonymous(request):
            require(
                "authorization" not in request.headers,
                "OFFICIAL_AUTHENTICATION_REFUSED",
            )
            request.headers.pop("cookie", None)

        with httpx.Client(
            follow_redirects=False,
            timeout=TIMEOUT_S,
            headers={"User-Agent": USER_AGENT},
            event_hooks={"request": [anonymous]},
        ) as client:
            fetcher = make_official_fetcher(
                shared_policy=context.policy,
                source_policy_path=policy_path,
                expected_policy_sha=policy_sha,
                client=client,
                robots_cache_store=robots_cache.shared_cache(),
                capture_guard=guard,
                wait_for_capture=wait_for_capture if self.wait_for_capture else None,
                clock=self.clock,
                archive_dir=ROOT / "artifacts/jra_archive",
            )
            try:
                collector = OfficialCollector(
                    fetcher=fetcher,
                    policy_path=policy_path,
                    expected_policy_sha=policy_sha,
                    clock=self.clock,
                    jockey_sources=runtime.get("config", {}).get("official_jockey_sources"),
                )
                if self._cache_policy_sha != policy_sha:
                    self._entries_cache.clear()
                    self._cache_policy_sha = policy_sha
                collector.entries_cache = self._entries_cache
                collect = collector.collect_settlement if settlement else collector.collect_live
                return collect(
                    entry_receipt=runtime["entry"],
                    expected_entry_receipt_sha=runtime["entry_sha"],
                    day=day,
                    race_ids=[race_id],
                )
            finally:
                self.requests_sent += fetcher.requests_sent

    def results(self, profile, policy_path, policy_sha, runtime, day, race_id, output):
        from .settlement import write_native_settlement

        official = self.collect(
            profile, policy_path, policy_sha, runtime, day, race_id, settlement=True
        )
        policy, fingerprint = M.strict_policy(policy_path)
        require(fingerprint == policy_sha, "SOURCE_POLICY_CHANGED_BEFORE_SETTLEMENT")
        source = {
            "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_SOURCE_V1",
            "status": "PREPARED",
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "race_id": race_id,
            "day": day.isoformat(),
            "entry_receipt_sha": runtime["entry_sha"],
            "official_receipts": official["receipts"],
            "official_receipt_shas": official["receipt_shas"],
            "source_policy_sha256": policy_sha,
        }
        source["receipt_sha"] = identity_sha(source)
        source_path = M.publish(
            output, "settlement-source.json", json.loads(canonical_json(source))
        )
        with bound_session(profile) as session:
            self.database_connected = True
            require(
                M.file_sha(runtime["config_path"]) == runtime["config_file_sha"],
                "NATIVE_ACTIVATION_CHANGED_BEFORE_SETTLEMENT",
            )
            require(
                M.strict_policy(policy_path)[1] == policy_sha,
                "SOURCE_POLICY_CHANGED_BEFORE_SETTLEMENT",
            )
            written = write_native_settlement(
                session,
                settlement_receipts=official["receipts"],
                expected_receipt_shas=official["receipt_shas"],
                entry_receipt=runtime["entry"],
                expected_entry_receipt_sha=runtime["entry_sha"],
                policy=policy,
                expected_policy_sha=policy_sha,
                clock=self.clock,
            )
        path = M.publish(output, "settlement-receipt.json", written)
        business_rows_written = (
            written["fact_rows_inserted"]
            + written["result_rows_enriched"]
            + written["body_weight_rows_filled"]
        )
        marker = {
            "kind": "SOURCE_EXCLUSIVE180_SETTLEMENT_COMMIT_V1",
            "status": "COMMITTED",
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "race_id": race_id,
            "day": day.isoformat(),
            "receipt_path": str(path),
            "receipt_file_sha": M.file_sha(path),
            "receipt_sha": written["receipt_sha"],
            "source_path": str(source_path),
            "source_file_sha": M.file_sha(source_path),
            "committed_at": self.clock().isoformat(),
            "written": business_rows_written,
        }
        marker["commit_sha"] = identity_sha(marker)
        marker_path = M.publish(output, "settlement-receipt.committed.json", marker)
        return {
            "status": "NATIVE_RESULTS_COMMITTED",
            "race_id": race_id,
            "receipt_path": str(path),
            "receipt_file_sha": M.file_sha(path),
            "commit_marker_path": str(marker_path),
            "business_rows_written": business_rows_written,
            "reused_races": written["reused_races"],
            "payout_coverage": "WIN_PER_100_YEN; PLACE_EXOTIC_RECEIPTS_ONLY",
            "old_model_rows_written": 0,
            "main_prediction_rows_written": 0,
            "decision_rows_written": 0,
        }

    def refresh(self, profile, policy_path, policy_sha, runtime, day, race_id, output):
        with bound_session(profile, read_only=True) as session:
            self.database_connected = True
            race = session.get(Race, race_id)
            require(
                race is not None and race.race_date == day,
                "NATIVE_CURRENT_RACE_NOT_INGESTED",
            )
            require(
                session.scalar(
                    select(RaceResult.race_id).where(RaceResult.race_id == race_id).limit(1)
                )
                is None,
                "NATIVE_RUNTIME_RESULTS_ALREADY_EXIST",
            )
            expected = {
                (r["horse_id"], r["horse_number"])
                for r in runtime["entry"]["native_rows"]
                if r["race_id"] == race_id and r["race_date"] == day.isoformat()
            }
            entries = list(session.scalars(select(RaceHorse).where(RaceHorse.race_id == race_id)))
            require(
                expected and {(r.horse_id, r.horse_number) for r in entries} == expected,
                "NATIVE_RUNTIME_WHOLE_FIELD_DIFFERS",
            )
            proofs = list(
                session.scalars(
                    select(RaceHorseFieldProvenance).where(
                        RaceHorseFieldProvenance.race_id == race_id
                    )
                )
            )
            require(
                all(p.source in ALLOWED for p in proofs)
                and {
                    p.horse_id
                    for p in proofs
                    if p.field_group == "entry_static" and p.source == "jrdb"
                }
                == {r.horse_id for r in entries},
                "NATIVE_RUNTIME_ENTRY_PROOF_REQUIRED",
            )
        require(
            hashlib.sha256(runtime["config_bytes"]).hexdigest() == runtime["config_file_sha"],
            "NATIVE_CONFIG_SNAPSHOT_BYTES_DIFFER",
        )
        require(
            M.file_sha(runtime["config_path"]) == runtime["config_file_sha"],
            "NATIVE_ACTIVATION_CHANGED_BEFORE_QUOTE",
        )
        snapshot_path = M.publish_bytes(
            output, "model-config.snapshot.json", runtime["config_bytes"]
        )
        official = self.collect(profile, policy_path, policy_sha, runtime, day, race_id)
        policy, fingerprint = M.strict_policy(policy_path)
        require(fingerprint == policy_sha, "SOURCE_POLICY_CHANGED_BEFORE_PREDICTION")
        if self.quote_recorder is not None:
            self.odds_capture = self.quote_recorder(official.get("win_place_quotes", {}).get(race_id))
        projection = build_native_live_projection(
            runtime["history"],
            entry_receipt=runtime["entry"],
            expected_entry_receipt_sha=runtime["entry_sha"],
            official_receipts=official["receipts"],
            expected_official_receipt_shas=official["receipt_shas"],
            expected_history_sha=runtime["config"]["history_raw_rows_sha"],
            day=day,
            cutoff=self.clock(),
            policy=policy,
            race_ids=[race_id],
            expected_history_fast_sha=runtime["history"].audit.get("fast_frame_sha"),
        )
        prediction = predict_native(
            runtime["production"],
            projection,
            clock=self.clock,
            additions=runtime.get("additions"),
            **({"capture_clr": True} if self.capture_clr else {}),
        )
        minimum_seconds_to_post = 0
        if self.require_early_sk:
            from horseracing_eval.jrdb_production204 import active_early_head

            policy = SK_TIME_BLEND_POLICY
            minimum_seconds_to_post = policy["early_threshold_seconds"]
            post = dt.datetime.fromisoformat(projection.audit["post_times"][race_id])
            require(
                (post - self.clock()).total_seconds() > minimum_seconds_to_post,
                "NATIVE_EARLY_SK_WINDOW_ELAPSED",
            )
            blend = prediction.audit.get("sk_blend", {})
            expected_head = active_early_head(runtime["config"], day) or "winSK"
            require(
                prediction.audit.get("head") == expected_head
                and blend.get("time_policy") == policy
                and (blend.get("weights") or {}).get("winSK") == policy["early_conditional_weight"],
                "NATIVE_EARLY_SK_BLEND_REQUIRED",
            )
        run_id = uuid.uuid4()
        receipt = prepare_compute_receipt(
            runtime=runtime,
            projection=projection,
            prediction=prediction,
            official=official,
            run_id=run_id,
            policy_sha=policy_sha,
            model_config_snapshot_path=snapshot_path,
            odds_capture=self.odds_capture,
        )
        path = M.publish(output, "compute-receipt.json", receipt)
        file_sha = M.file_sha(path)
        with bound_session(profile) as session:
            require(
                M.file_sha(runtime["config_path"]) == runtime["config_file_sha"],
                "NATIVE_ACTIVATION_CHANGED_BEFORE_WRITE",
            )
            require(
                M.strict_policy(policy_path)[1] == policy_sha,
                "SOURCE_POLICY_CHANGED_BEFORE_WRITE",
            )
            written = persist_native_refresh(
                session,
                projection=projection,
                prediction=prediction,
                official_receipts=official["receipts"],
                run_id=run_id,
                receipt_path=path,
                receipt_file_sha=file_sha,
                model_version=receipt["model_version"],
                computed_at=dt.datetime.fromisoformat(receipt["computed_at"]),
                clock=self.clock,
                minimum_seconds_to_post=minimum_seconds_to_post,
            )
        marker = {
            "kind": "SOURCE_EXCLUSIVE180_COMMIT_V1",
            "status": "COMMITTED",
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "run_id": str(run_id),
            "race_id": race_id,
            "model_version": receipt["model_version"],
            "receipt_path": str(path),
            "receipt_file_sha": file_sha,
            "receipt_sha": receipt["receipt_sha"],
            "committed_at": self.clock().isoformat(),
            "written": written["market_rows"],
            "write_counts": written,
        }
        marker["commit_sha"] = identity_sha(marker)
        marker_path = M.publish(output, "compute-receipt.committed.json", marker)
        if self.capture_clr:
            self.committed_prediction = prediction
        return {
            "status": "NATIVE_REFRESH_COMMITTED",
            "run_id": str(run_id),
            "model_version": receipt["model_version"],
            "receipt_path": str(path),
            "receipt_file_sha": file_sha,
            "commit_marker_path": str(marker_path),
            "business_rows_written": sum(
                written[k] for k in ("race_rows", "entry_rows", "market_rows")
            ),
            "written": written,
        }


def prepare_day_entries(
    backend, result, *, day, policy, policy_path, policy_sha, database_profile,
    model_config, output, clock,
):
    from horseracing_eval.source_calendar180 import validate_official_calendar_receipt
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from scripts.jrdb_morning184 import common as automation

    from . import activate

    def check_window(_url=None):
        today = clock().astimezone(M.JST).date()
        require(
            today <= day <= today + dt.timedelta(days=1),
            "NATIVE_NEXT_DAY_ENTRIES_ONLY",
        )

    check_window()
    journal = ROOT / "artifacts/source-exclusive180/service" / day.isoformat() / "day-entries"
    pending = journal / "entry-receipt.json"
    intent = journal / "write-intent.json"
    try:
        with automation.lock(journal / "import.lock"):
            check_window()
            config = _read(model_config)
            require(
                config.get("status") == "ACTIVE"
                and config.get("source_contract_version") == VERSION
                and config.get("source_contract_sha") == CONTRACT_SHA
                and config.get("activation_sha")
                == identity_sha({k: v for k, v in config.items() if k != "activation_sha"}),
                "NATIVE_NEXT_DAY_ACTIVATION_INVALID",
            )
            calendar = _read(config["official_calendar_path"], config["official_calendar_file_sha"])
            validate_official_calendar_receipt(calendar)
            stamp = day.isoformat()
            require(
                calendar == config.get("official_calendar")
                and calendar["coverage_from"] <= stamp <= calendar["coverage_through"],
                "NATIVE_NEXT_DAY_CALENDAR_UNAVAILABLE",
            )
            venues = calendar["venues_by_day"].get(stamp)
            require(venues, "NATIVE_NEXT_DAY_NOT_SCHEDULED")
            require(stamp in policy.get("capture_only_dates", []), "ENTRY_DAY_NOT_APPROVED")
            metadata = config["entry_receipts"].get(stamp)
            profile = M.read_profile(database_profile)
            written = 0
            if metadata is None:
                recovery = pending.exists()
                if not recovery:
                    if intent.exists():
                        result["business_write_state"] = "EXECUTION_STARTED"
                        raise ServiceNotReady("NATIVE_DAY_ENTRY_COMMIT_UNCONFIRMED")
                    manifest, path = backend.collect_entries(
                        profile, policy_path, policy_sha, day, output, before_send=check_window,
                    )
                    require(manifest.get("venues") == venues, "NATIVE_DAY_ENTRY_VENUES_DIFFER")
                try:
                    with activate.entry_registration_lock(model_config):
                        current = _read(model_config)
                        require(
                            stamp not in current["entry_receipts"]
                            and current["official_calendar_file_sha"] == config["official_calendar_file_sha"],
                            "NATIVE_DAY_ENTRY_REGISTRATION_PENDING",
                        )
                        if not recovery:
                            check_window()
                            store = ArtifactStore(journal)

                            def begin_commit():
                                check_window()
                                store.write_json(intent.name, {
                                    "day": stamp,
                                    "manifest_path": str(path),
                                    "manifest_file_sha": M.file_sha(path),
                                })
                                result["business_write_state"] = "EXECUTION_STARTED"

                            receipt = backend.entries(
                                profile, manifest, day, policy, "current", policy_path=policy_path,
                                expected_policy_sha=policy_sha, before_commit=begin_commit,
                            )
                            receipt["entry_import_origin"] = "day_refresh"
                            receipt["receipt_sha"] = identity_sha({
                                k: v for k, v in receipt.items() if k != "receipt_sha"
                            })
                            store.write_json(pending.name, receipt)
                            written = receipt["entries"] + receipt["races"]
                        result["business_write_state"] = "EXECUTION_STARTED"
                        journal_record = _read(intent)
                        manifest = _read(journal_record["manifest_path"], journal_record["manifest_file_sha"])
                        receipt = _read(pending)
                        require(
                            receipt.get("day") == journal_record.get("day") == manifest.get("day") == stamp
                            and receipt.get("status") == "COMMITTED"
                            and receipt.get("raw_sha256")
                            == {k: v["sha256"] for k, v in manifest["files"].items()}
                            and receipt.get("receipt_sha")
                            == identity_sha({k: v for k, v in receipt.items() if k != "receipt_sha"}),
                            "NATIVE_DAY_ENTRY_COMMIT_UNCONFIRMED",
                        )
                        result.update(business_write_state="COMMITTED", business_rows_written=written)
                        backend.verify_entry_rows(profile, day, receipt)
                        require(
                            M.strict_policy(policy_path)[1] == policy_sha,
                            "NATIVE_DAY_ENTRY_POLICY_CHANGED_BEFORE_REGISTRATION",
                        )
                        config = activate._register_entry_locked(
                            config_path=model_config, receipt_path=pending,
                            expected_receipt_sha=M.file_sha(pending), expected_entry=None,
                        )
                except ValueError as error:
                    if str(error) == "NATIVE_CONFIG_REGISTRATION_BUSY":
                        raise ServiceNotReady("NATIVE_DAY_ENTRY_REGISTRATION_PENDING") from None
                    raise
            registered = config["entry_receipts"][stamp]
            receipt = load_entry_runtime(model_config, day=day)["entry"]
            require(
                sorted({row["venue_code"] for row in receipt["native_rows"]}) == venues,
                "NATIVE_DAY_ENTRY_VENUES_DIFFER",
            )
            if metadata is not None:
                backend.verify_entry_rows(profile, day, receipt)
            result.update(
                status="NATIVE_DAY_ENTRIES_READY",
                business_rows_written=written,
                business_write_state="NOT_STARTED" if metadata is not None else "COMMITTED",
                entry_receipt_path=registered["path"],
                entry_receipt_file_sha=registered["file_sha"],
                entry_reused=metadata is not None,
            )
    except automation.AutomationNotReady as error:
        reason = (
            "NATIVE_DAY_ENTRY_IMPORT_IN_PROGRESS" if str(error) == "AUTOMATION_ALREADY_ACTIVE"
            else "NATIVE_DAY_ENTRY_JOURNAL_INVALID"
        )
        raise ServiceNotReady(reason) from None


def run_service(
    action,
    day,
    *,
    race_id=None,
    policy_path,
    database_profile,
    output,
    model_config=DEFAULT_MODEL_CONFIG,
    entry_manifest=None,
    expected_entry_manifest_sha=None,
    write_profile=None,
    collect_entries=False,
    send=False,
    backend=None,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    require(action in ACTIONS and type(send) is bool, "INVALID_NATIVE_RUNTIME_ACTION")
    day = dt.date.fromisoformat(str(day))
    result = {
        "kind": "SOURCE_EXCLUSIVE180_SERVICE_V1",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "action": action,
        "day": day.isoformat(),
        "race_id": race_id,
        "status": "NOT_READY",
        "requests_sent": 0,
        "database_connected": False,
        "business_rows_written": 0,
        "business_write_state": "NOT_STARTED",
        "owner_fallback": False,
        "legacy_model_fallback": False,
        "netkeiba_requests": 0,
        "full_training_and_prediction_migration_proven": False,
        "old_model_rows_written": 0,
        "main_prediction_rows_written": 0,
        "decision_rows_written": 0,
        "reasons": [],
    }
    backend = backend or RuntimeBackend(clock=clock, wait_for_capture=action == "refresh")
    try:
        policy, fingerprint = M.strict_policy(policy_path)
        M.publish(
            output,
            "plan.json",
            {
                **result,
                "status": "PLAN_ONLY",
                "send_requested": send,
                "policy_path": str(Path(policy_path).absolute()),
                "policy_sha": fingerprint,
                "database_profile_path": str(Path(database_profile).absolute()),
                "model_config_path": str(Path(model_config).absolute()),
            },
        )
        entry_runtime = None
        import_entries = False
        if send and action == "refresh" and race_id is None:
            today = clock().astimezone(M.JST).date()
            import_entries = day > today
            if day == today:
                try:
                    entry_runtime = backend.load_entry_runtime(model_config, day, policy)
                except ServiceNotReady as error:
                    if str(error) != "NATIVE_ENTRY_RECEIPT_NOT_REGISTERED":
                        raise
                    import_entries = True
        if not send:
            result.update(status="DRY_RUN", reasons=["NO_SEND_REQUESTED"])
        elif import_entries:
            prepare_day_entries(
                backend, result, day=day, policy=policy, policy_path=policy_path,
                policy_sha=fingerprint, database_profile=database_profile,
                model_config=model_config, output=output, clock=clock,
            )
        elif action == "entries":
            require(
                write_profile in {"current", "jrdb_canonical"},
                "EXPLICIT_WRITE_PROFILE_REQUIRED",
            )
            require(type(collect_entries) is bool, "EXPLICIT_ENTRY_COLLECTION_FLAG_REQUIRED")
            require(
                not collect_entries or entry_manifest is None,
                "ENTRY_INPUT_MODES_CONFLICT",
            )
            require(
                collect_entries
                or entry_manifest is not None
                and expected_entry_manifest_sha is not None,
                "EXPLICIT_APPROVED_ENTRY_MANIFEST_REQUIRED",
            )
            require(
                write_profile in {"current", "jrdb_canonical"},
                "EXPLICIT_WRITE_PROFILE_REQUIRED",
            )
            profile = M.read_profile(database_profile)
            if collect_entries:
                manifest, path = backend.collect_entries(
                    profile, policy_path, fingerprint, day, output
                )
                result["entry_input_manifest_path"] = str(path)
                result["entry_input_manifest_file_sha"] = M.file_sha(path)
            else:
                manifest = _read(entry_manifest, expected_entry_manifest_sha)
            require(
                M.strict_policy(policy_path)[1] == fingerprint,
                "SOURCE_POLICY_CHANGED_BEFORE_ENTRY_WRITE",
            )
            result["business_write_state"] = "EXECUTION_STARTED"
            receipt = backend.entries(
                profile,
                manifest,
                day,
                policy,
                write_profile,
                policy_path=policy_path,
                expected_policy_sha=fingerprint,
            )
            M.publish(output, "entry-receipt.json", receipt)
            result.update(
                status="NATIVE_ENTRIES_COMMITTED",
                entry_receipt_sha=identity_sha(receipt),
                business_rows_written=receipt["entries"] + receipt["races"],
                business_write_state="COMMITTED",
            )
        else:
            require(
                race_id is None or isinstance(race_id, str) and re.fullmatch(r"[0-9]{12}", race_id),
                "EXPLICIT_CANONICAL_RACE_ID_REQUIRED",
            )
            base = entry_runtime or backend.load_entry_runtime(model_config, day, policy)
            profile = M.read_profile(database_profile)
            rows = base["entry"].get("native_rows", [])
            require(
                rows and base["entry"].get("day") == day.isoformat(),
                "NATIVE_DAY_ENTRY_SCOPE_REQUIRED",
            )
            posts = {}
            for row in rows:
                rid, post = row["race_id"], dt.datetime.fromisoformat(row["post_time"])
                require(
                    post.tzinfo is not None
                    and row["race_date"] == day.isoformat()
                    and re.fullmatch(r"[0-9]{12}", rid),
                    "NATIVE_DAY_ENTRY_SCOPE_INVALID",
                )
                require(rid not in posts or posts[rid] == post, "NATIVE_DAY_HEADER_CONFLICT")
                posts[rid] = post
            require(
                race_id is None or race_id in posts,
                "NATIVE_RUNTIME_RACE_NOT_IN_APPROVED_ENTRY",
            )
            selected = [race_id] if race_id else sorted(posts, key=lambda r: (posts[r], r))
            prediction_runtime = None
            result["races"] = []

            def checked_day_policy():
                try:
                    current = M.strict_policy(policy_path)[1]
                except ValueError:
                    raise ServiceNotReady("SOURCE_POLICY_CHANGED_DURING_DAY") from None
                require(current == fingerprint, "SOURCE_POLICY_CHANGED_DURING_DAY")

            for rid in selected:
                target_output = Path(output) if race_id else Path(output) / "races" / rid
                sent_before = backend.requests_sent
                try:
                    checked_day_policy()
                    boundary = backend.race_boundary(profile, base, day, rid)
                    after_post = clock() >= boundary
                    if action == "quote" and after_post:
                        require(race_id is None, "NATIVE_QUOTE_RACE_ALREADY_STARTED")
                        continue
                    if action == "results" and not after_post:
                        require(race_id is None, "NATIVE_RESULTS_RACE_NOT_STARTED")
                        continue
                    if action == "results" or action == "refresh" and after_post:
                        result["business_write_state"] = "EXECUTION_STARTED"
                        execution = backend.results(
                            profile,
                            policy_path,
                            fingerprint,
                            base,
                            day,
                            rid,
                            target_output,
                        )
                    else:
                        if prediction_runtime is None:
                            prediction_runtime = backend.load_runtime(model_config, day, policy)
                        result["business_write_state"] = "EXECUTION_STARTED"
                        execution = backend.refresh(
                            profile,
                            policy_path,
                            fingerprint,
                            prediction_runtime,
                            day,
                            rid,
                            target_output,
                        )
                    require(
                        execution.get("status")
                        in {"NATIVE_REFRESH_COMMITTED", "NATIVE_RESULTS_COMMITTED"},
                        "NATIVE_RACE_EXECUTION_NOT_COMMITTED",
                    )
                    child = {
                        "kind": "SOURCE_EXCLUSIVE180_RACE_RESULT_V1",
                        "source_contract_version": VERSION,
                        "source_contract_sha": CONTRACT_SHA,
                        "day": day.isoformat(),
                        "race_id": rid,
                        "requests_sent": backend.requests_sent - sent_before,
                        "business_write_state": "COMMITTED",
                        "committed": True,
                        "reasons": [],
                        **execution,
                    }
                except Exception as error:
                    if race_id is not None or not race_not_ready(error):
                        raise
                    # A recoverable refusal must never conceal a policy change.
                    checked_day_policy()
                    child = {
                        "kind": "SOURCE_EXCLUSIVE180_RACE_RESULT_V1",
                        "source_contract_version": VERSION,
                        "source_contract_sha": CONTRACT_SHA,
                        "day": day.isoformat(),
                        "race_id": rid,
                        "status": "NOT_READY",
                        "reasons": [safe_reason(error)],
                        "requests_sent": backend.requests_sent - sent_before,
                        "business_rows_written": 0,
                        "business_write_state": "REFUSED",
                        "committed": False,
                        "old_model_rows_written": 0,
                        "main_prediction_rows_written": 0,
                        "decision_rows_written": 0,
                    }
                if race_id is None:
                    child_path = M.publish(target_output, "race-result.json", child)
                    child = {
                        **child,
                        "child_result_path": str(child_path),
                        "child_result_file_sha": M.file_sha(child_path),
                    }
                result["races"].append(child)
                known = [r for r in result["races"] if r["committed"]]
                result["business_rows_written"] = sum(r["business_rows_written"] for r in known)
                result["business_write_state"] = (
                    "PARTIALLY_COMMITTED"
                    if len(known) < len(result["races"]) and known
                    else "COMMITTED"
                    if known
                    else "REFUSED"
                )
            if race_id is not None:
                result.update(
                    result["races"][0], kind=result["kind"], business_write_state="COMMITTED"
                )
            else:
                successes = [r for r in result["races"] if r["committed"]]
                failures = [r for r in result["races"] if not r["committed"]]
                result.update(
                    status="NATIVE_DAY_REFRESH_PARTIAL"
                    if successes and failures
                    else "NOT_READY"
                    if failures
                    else "NATIVE_DAY_REFRESH_COMMITTED"
                    if successes
                    else "NATIVE_DAY_IDLE",
                    business_rows_written=sum(r["business_rows_written"] for r in successes),
                    committed_races=len(successes),
                    not_ready_races=len(failures),
                    reasons=["NATIVE_DAY_RACE_NOT_COMMITTED"] if failures else [],
                    business_write_state="PARTIALLY_COMMITTED"
                    if successes and failures
                    else "REFUSED"
                    if failures
                    else "COMMITTED"
                    if successes
                    else "NOT_STARTED",
                )
        result["requests_sent"] = backend.requests_sent
        result["database_connected"] = getattr(backend, "database_connected", False)
    except NativeRuntimeDeadline:
        result.update(
            status="NOT_READY",
            reasons=["NATIVE_RUNTIME_SELF_DEADLINE_EXCEEDED"],
            requests_sent=backend.requests_sent,
            database_connected=getattr(backend, "database_connected", False),
        )
        if result["business_write_state"] == "EXECUTION_STARTED":
            result.update(business_rows_written=None, business_write_state="COMMIT_NOT_CONFIRMED")
    except Exception as error:
        reason = safe_reason(error)
        result.update(status="NOT_READY", reasons=[reason], requests_sent=backend.requests_sent)
        result["database_connected"] = getattr(backend, "database_connected", False)
        if result["business_write_state"] == "EXECUTION_STARTED":
            if isinstance(error, CaptureWindowRefused):
                result["business_write_state"] = "REFUSED"
            else:
                result.update(business_rows_written=None, business_write_state="COMMIT_NOT_CONFIRMED")
    M.publish(output, "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=ACTIONS, required=True)
    parser.add_argument("--date", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--race-id")
    parser.add_argument("--database-profile", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--entry-manifest", type=Path)
    parser.add_argument("--entry-manifest-sha")
    parser.add_argument("--collect-entries", action="store_true")
    parser.add_argument("--write-profile", choices=("current", "jrdb_canonical"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args(argv)
    try:
        with runtime_deadline(send=args.send, day_scope=args.race_id is None):
            result = run_service(
                args.action,
                args.date,
                race_id=args.race_id,
                policy_path=args.policy,
                database_profile=args.database_profile,
                output=args.out,
                model_config=args.model_config,
                entry_manifest=args.entry_manifest,
                expected_entry_manifest_sha=args.entry_manifest_sha,
                collect_entries=args.collect_entries,
                write_profile=args.write_profile,
                send=args.send,
            )
    except (NativeRuntimeDeadline, ServiceNotReady) as error:
        # Covers unsupported CLI platforms and an alarm outside run_service's
        # execution try-block (for example while publishing its final receipt).
        deadline = isinstance(error, NativeRuntimeDeadline)
        result = {
            "kind": "SOURCE_EXCLUSIVE180_SERVICE_V1",
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "action": args.action,
            "day": args.date.isoformat(),
            "race_id": args.race_id,
            "status": "NOT_READY",
            "reasons": ["NATIVE_RUNTIME_SELF_DEADLINE_EXCEEDED"]
            if deadline
            else [safe_reason(error)],
            "requests_sent": None if deadline else 0,
            "business_rows_written": None if deadline else 0,
            "business_write_state": "COMMIT_NOT_CONFIRMED" if deadline else "NOT_STARTED",
            "legacy_model_fallback": False,
            "old_model_rows_written": 0,
            "main_prediction_rows_written": 0,
            "decision_rows_written": 0,
            "owner_fallback": False,
        }
        name = (
            "self-deadline-result.json"
            if (Path(args.out) / "result.json").exists()
            else "result.json"
        )
        try:
            M.publish(args.out, name, result)
        except (OSError, ValueError):
            pass
    print(
        canonical_json(
            {k: result[k] for k in ("status", "reasons", "requests_sent", "business_rows_written")}
        ).decode()
    )
    return (
        0
        if result["status"]
        in {
            "DRY_RUN",
            "NATIVE_REFRESH_COMMITTED",
            "NATIVE_ENTRIES_COMMITTED",
            "NATIVE_RESULTS_COMMITTED",
            "NATIVE_DAY_REFRESH_COMMITTED",
            "NATIVE_DAY_ENTRIES_READY",
            "NATIVE_DAY_IDLE",
        }
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
