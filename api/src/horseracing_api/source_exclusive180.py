"""Read-only native-series serving; strict mode never queries a legacy prediction."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from horseracing_db.enums import EntryStatus
from horseracing_db.models import RaceHorse
from horseracing_eval import head_display210, market_mix
from horseracing_eval import source_exclusive180 as C
from horseracing_eval.independent_heads import repository_root
from horseracing_eval.jrdb_production191 import fallback_quality, head_quality
from horseracing_eval.jrdb_production191 import validate_adoption as validate_clr
from horseracing_eval.jrdb_production187 import validate_adoption as validate_blend
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .deps import get_session
from .market_ev import MARKET_EV_THRESHOLD, build_market_ev
from .queries import (
    get_race,
    market_ev_rows,
    race_ids_with_results,
    races_on_date,
    started_win_odds_by_horse,
)
from .routers import market_ev as legacy
from .schemas import (
    MarketEvAvailable,
    MarketEvDayItem,
    MarketEvDayResponse,
    MarketEvProspectiveResponse,
    MarketEvUnavailable,
)

ROOT = repository_root()
router = APIRouter()

# Public literals only; arbitrary exception text never becomes API metadata.
_PUBLIC_REASON_CODES = frozenset(
    {
        "ACTIVE",
        "BEFORE_SOURCE_ONLY_CUTOVER_NOT_REQUALIFIED",
        "COMMITTED",
        "DUPLICATE_SOURCE_POLICY_KEY",
        "HORSERACING_SOURCE180_MODEL_CONFIG",
        "HORSERACING_SOURCE_CONTRACT",
        "HORSERACING_SOURCE_POLICY_PATH",
        "NATIVE_CURRENT_FIELD_CHANGED",
        "NATIVE_CURRENT_ODDS_INVALID",
        "NATIVE_HISTORY_COMPLETE",
        "NATIVE_PREDICTION_NOT_COMPUTED",
        "PASS",
        "PREPARED",
        "SOURCE_ACTIVATION_INVALID",
        "SOURCE_ACTIVATION_MISSING",
        "SOURCE_ACTIVATION_NOT_OBJECT",
        "SOURCE_ACTIVATION_SNAPSHOT_CHANGED",
        "SOURCE_COMMIT_FIELD_INCOMPLETE",
        "SOURCE_COMMIT_NOT_CONFIRMED",
        "SOURCE_COMPUTE_RECEIPT_CHANGED",
        "SOURCE_COMPUTE_RECEIPT_INVALID",
        "SOURCE_CUTOVER_IN_FUTURE",
        "SOURCE_EXCLUSIVE180_COMMIT_V1",
        "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1",
        "SOURCE_HEAD_NOT_QUALIFIED",
        "SOURCE_SK10AM_RECEIPT_NOT_QUALIFIED",
        "SOURCE_SK204_RECEIPT_NOT_QUALIFIED",
        "SOURCE_HISTORICAL_MODEL_BINDING_DIFFERS",
        "SOURCE_HISTORY_COVERAGE_AMBIGUOUS",
        "SOURCE_HISTORY_COVERAGE_INVALID",
        "SOURCE_HISTORY_DAYS_AMBIGUOUS",
        "SOURCE_HISTORY_DAYS_INVALID",
        "SOURCE_HISTORY_DAY_INVALID",
        "SOURCE_HISTORY_KEYS_INVALID",
        "SOURCE_HISTORY_NOT_OBJECT",
        "SOURCE_HISTORY_NOT_READY",
        "SOURCE_HISTORY_RACES_INCOMPLETE",
        "SOURCE_HISTORY_RACE_ID_INVALID",
        "SOURCE_HISTORY_VENUE_MISSING",
        "SOURCE_INPUT_OR_RECEIPT_NOT_READY",
        "SOURCE_INTERVAL_INVALID",
        "SOURCE_JSON_NOT_OBJECT",
        "SOURCE_MODEL_YEAR_UNSUPPORTED",
        "SOURCE_MODE_ACTIVATION_MISMATCH",
        "SOURCE_MODE_POLICY_MISMATCH",
        "SOURCE_MODE_REQUIRED",
        "SOURCE_POLICY_INVALID",
        "SOURCE_POLICY_MISSING",
        "SOURCE_POLICY_NOT_EXCLUSIVE",
        "SOURCE_POLICY_NOT_OBJECT",
        "SOURCE_POLICY_NOT_READY",
        "SOURCE_QUALITY_INVALID",
        "SOURCE_QUALITY_NOT_READY",
        "SOURCE_RECEIPT_DATE_DIFFERS",
        "SOURCE_RECEIPT_FIELD_DIFFERS",
        "SOURCE_RECEIPT_PATH_INVALID",
        "SOURCE_RECEIPT_RUN_DIFFERS",
        "SOURCE_SCHEDULED_HISTORY_MISSING",
        "SOURCE_SERVING_DAY_INVALID",
        "SOURCE_STORED_RUN_MIXED",
        "SOURCE_STORED_VALUES_DIFFER",
        "SOURCE_TIMESTAMP_NOT_AWARE",
        "UNAVAILABLE",
    }
)


class ExclusiveSourceInfo(BaseModel):
    status: Literal["exclusive", "unavailable", "legacy_historical"]
    source_contract_version: Literal["jrdb-jra-native180-v1"] | None = C.VERSION
    allowed_sources: list[Literal["jrdb", "jra_official"]] = ["jrdb", "jra_official"]
    effective_model_version: str | None = None
    reason: str | None = None
    history_through: dt.date | None = None


class SourceMarketEvAvailable(MarketEvAvailable):
    source: ExclusiveSourceInfo | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class SourceMarketEvUnavailable(MarketEvUnavailable):
    reason: Literal[
        "not_computed", "field_changed", "odds_unavailable", "source_unavailable"
    ]
    source: ExclusiveSourceInfo | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


SourceMarketEvResponse = Annotated[
    SourceMarketEvAvailable | SourceMarketEvUnavailable, Field(discriminator="status")
]


class SourceMarketEvDayItem(MarketEvDayItem):
    reason: Literal["field_changed", "odds_unavailable", "source_unavailable"] | None


class SourceMarketEvDayResponse(MarketEvDayResponse):
    items: list[SourceMarketEvDayItem]
    source: ExclusiveSourceInfo | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def runtime_policy():
    path = Path(
        os.environ.get(
            "HORSERACING_SOURCE_POLICY_PATH", ROOT / "config/source-operations.json"
        )
    )
    policy = C.load_policy(path)
    mode = C.source_only_mode(policy)
    expected = os.environ.get("HORSERACING_SOURCE_CONTRACT")
    C.require(
        not expected or (expected == C.VERSION and mode), "SOURCE_MODE_POLICY_MISMATCH"
    )
    config_path = Path(
        os.environ.get(
            "HORSERACING_SOURCE180_MODEL_CONFIG",
            ROOT / "config/source-exclusive-model180.json",
        )
    )
    if not mode and config_path.exists():
        C.require(
            _object(config_path).get("status") != "ACTIVE",
            "SOURCE_MODE_ACTIVATION_MISMATCH",
        )
    return policy, mode


def _object(path):
    value = json.loads(Path(path).read_bytes())
    C.require(isinstance(value, dict), "SOURCE_JSON_NOT_OBJECT")
    return value


def _artifact(value):
    path = Path(value).absolute()
    C.require(
        ".." not in path.parts
        and path.resolve().is_relative_to(
            (ROOT / "artifacts/source-exclusive180").resolve()
        )
        and not any(p.is_symlink() for p in (path, *path.parents))
        and path.is_file(),
        "SOURCE_RECEIPT_PATH_INVALID",
    )
    return path


def _quality_artifact(value, activation):
    path = Path(value).absolute()
    if path.resolve().is_relative_to(
        (ROOT / "artifacts/source-exclusive180").resolve()
    ):
        return _artifact(path)
    adoption = next(
        (
            name
            for name in ("jrdb_clr_adoption", "jrdb_b50_adoption", "jrdb112_adoption")
            if activation.get(name) is not None
        ),
        "jrdb112_adoption",
    )
    directory = {
        "jrdb_clr_adoption": "source-adoption191",
        "jrdb_b50_adoption": "source-adoption187",
        "jrdb112_adoption": "source-adoption183",
    }[adoption]
    descriptor = activation.get(adoption, {})
    promotion = Path(descriptor.get("promotion_path", ""))
    C.require(
        path.is_file()
        and path.name == "quality.json"
        and ".." not in path.parts
        and not any(p.is_symlink() for p in (path, *path.parents))
        and path.resolve().is_relative_to((ROOT / ("artifacts/" + directory)).resolve())
        and promotion.is_absolute()
        and path.parent == promotion.parent,
        "SOURCE_QUALITY_PATH_INVALID",
    )
    return path


def read_activation(policy, day):
    path = Path(
        os.environ.get(
            "HORSERACING_SOURCE180_MODEL_CONFIG",
            ROOT / "config/source-exclusive-model180.json",
        )
    )
    C.require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "SOURCE_ACTIVATION_MISSING",
    )
    value = _object(path)
    quality_path = _quality_artifact(value["quality_path"], value)
    digest = C.file_sha(quality_path)
    quality = _object(quality_path)
    validation_day = day
    if value.get("jrdb_b50_adoption") is not None:
        # Validate the current release's authority without backdating it to an
        # archived race. Each stored receipt still uses its own snapshot/date.
        adopted = _time(value.get("adopted_at"))
        C.require(adopted <= dt.datetime.now(dt.UTC), "SOURCE_CUTOVER_IN_FUTURE")
        validation_day = max(
            day, adopted.astimezone(dt.timezone(dt.timedelta(hours=9))).date()
        )
    C.validate_activation(
        value,
        policy=policy,
        quality=quality,
        quality_file_sha=digest,
        day=validation_day,
    )
    C.require(
        quality.get("legacy_mapping_dependency") is False, "SOURCE_QUALITY_INVALID"
    )
    return value, quality, C.file_sha(path)


def archive_fence(policy):
    """An immutable cutover boundary, never a fallback for a new native-era race."""
    path = Path(
        os.environ.get(
            "HORSERACING_SOURCE180_MODEL_CONFIG",
            ROOT / "config/source-exclusive-model180.json",
        )
    )
    value = _object(path)
    stamp = _time(value.get("source_mode_started_at", value.get("activated_at")))
    C.require(stamp <= dt.datetime.now(dt.UTC), "SOURCE_CUTOVER_IN_FUTURE")
    fence = stamp.astimezone(dt.timezone(dt.timedelta(hours=9))).date()
    read_activation(policy, fence)
    return fence


def archived_response(response):
    info = ExclusiveSourceInfo(
        status="legacy_historical",
        source_contract_version=None,
        allowed_sources=[],
        effective_model_version=getattr(response, "model_version", None),
        reason="BEFORE_SOURCE_ONLY_CUTOVER_NOT_REQUALIFIED",
    )
    if isinstance(response, MarketEvDayResponse):
        return SourceMarketEvDayResponse(**response.model_dump(), source=info)
    if isinstance(response, MarketEvAvailable):
        return SourceMarketEvAvailable(**response.model_dump(), source=info)
    if isinstance(response, MarketEvUnavailable):
        return SourceMarketEvUnavailable(**response.model_dump(), source=info)
    return response


def _time(value):
    stamp = dt.datetime.fromisoformat(str(value))
    C.require(stamp.tzinfo is not None, "SOURCE_TIMESTAMP_NOT_AWARE")
    return stamp.astimezone(dt.UTC)


def verified_receipt(rows, *, activation, quality, activation_file_sha, policy=None, bound=None):
    """Accept the completed receipt that describes every persisted row exactly."""
    C.require(bool(rows), "NATIVE_PREDICTION_NOT_COMPUTED")
    first = rows[0]
    C.require(
        len(
            {
                (r.booster, r.booster_sha256, str(r.run_id), r.model_version)
                for r in rows
            }
        )
        == 1,
        "SOURCE_STORED_RUN_MIXED",
    )
    path = _artifact(first.booster)
    C.require(
        C.file_sha(path) == first.booster_sha256, "SOURCE_COMPUTE_RECEIPT_CHANGED"
    )
    receipt = _object(path)
    C.require(
        receipt.get("receipt_sha")
        == C.digest({k: v for k, v in receipt.items() if k != "receipt_sha"})
        and receipt.get("kind") == "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1"
        and receipt.get("status") == "PREPARED",
        "SOURCE_COMPUTE_RECEIPT_INVALID",
    )
    marker = _object(_artifact(path.parent / "compute-receipt.committed.json"))
    C.require(
        marker.get("commit_sha")
        == C.digest({k: v for k, v in marker.items() if k != "commit_sha"})
        and marker.get("kind") == "SOURCE_EXCLUSIVE180_COMMIT_V1"
        and marker.get("status") == "COMMITTED"
        and marker.get("receipt_file_sha") == first.booster_sha256
        and marker.get("receipt_sha") == receipt["receipt_sha"]
        and Path(marker.get("receipt_path", "")).absolute() == path,
        "SOURCE_COMMIT_NOT_CONFIRMED",
    )
    for item in (receipt, marker):
        C.require(
            item.get("source_contract_sha") == C.CONTRACT_SHA
            and item.get("source_contract_version") == C.VERSION
            and item.get("race_id") == first.race_id
            and item.get("model_version") == first.model_version
            and item.get("run_id") == str(first.run_id),
            "SOURCE_RECEIPT_RUN_DIFFERS",
        )
    receipt_quality = quality
    receipt_activation = activation
    # Follow only the physically pinned187 predecessor and its183/180 pointers.
    historical_documents = [quality]
    if quality.get("jrdb_clr_adoption") is not None:
        historical_documents.append(fallback_quality(quality))
    historical_paths = {}
    for document in historical_documents:
        for path_key, sha_key in (
            ("base_quality_path", "base_quality_file_sha"),
            ("previous_quality_path", "previous_quality_file_sha"),
        ):
            if document.get(path_key) and document.get(sha_key):
                expected = document[sha_key]
                previous_path = historical_paths.setdefault(
                    expected, document[path_key]
                )
                C.require(
                    previous_path == document[path_key], "SOURCE_BASE_QUALITY_CHANGED"
                )
    if (
        receipt.get("activation_sha") != activation["activation_sha"]
        or receipt.get("model_config_file_sha") != activation_file_sha
    ):
        snapshot_path = _artifact(receipt.get("model_config_snapshot_path", ""))
        C.require(
            C.file_sha(snapshot_path) == receipt.get("model_config_file_sha"),
            "SOURCE_ACTIVATION_SNAPSHOT_CHANGED",
        )
        snapshot = _object(snapshot_path)
        snapshot_quality_sha = snapshot.get("quality_file_sha")
        permitted_quality = {activation.get("quality_file_sha"), *historical_paths}
        C.require(
            snapshot.get("activation_sha") == receipt.get("activation_sha")
            and snapshot.get("registration_sha") == activation.get("registration_sha")
            and snapshot_quality_sha in permitted_quality,
            "SOURCE_HISTORICAL_MODEL_BINDING_DIFFERS",
        )
        snapshot_quality = quality
        if snapshot_quality_sha != activation.get("quality_file_sha"):
            matched = historical_paths.get(snapshot_quality_sha)
            C.require(matched is not None, "SOURCE_BASE_QUALITY_CHANGED")
            previous_path = _quality_artifact(matched, snapshot)
            C.require(
                C.file_sha(previous_path) == snapshot_quality_sha,
                "SOURCE_BASE_QUALITY_CHANGED",
            )
            snapshot_quality = _object(previous_path)
        C.validate_activation(
            snapshot,
            policy=policy or {},
            quality=snapshot_quality,
            quality_file_sha=snapshot_quality_sha,
            day=dt.date.fromisoformat(receipt["race_date"]),
        )
        receipt_quality = snapshot_quality
        receipt_activation = snapshot
    head = next(
        (
            h
            for h, version in C.MODEL_VERSIONS.items()
            if version == first.model_version
        ),
        None,
    )
    if head == "winSK204":
        from horseracing_eval.jrdb_production204 import validate_receipt as validate_market_sk

        validate_market_sk(receipt, receipt_activation)
    elif head == "winSK10":
        from horseracing_eval.jrdb_production203 import validate_receipt as validate_early_sk

        validate_early_sk(receipt, receipt_activation)
    elif head == "winSK":
        from horseracing_eval.jrdb_production201 import validate_adoption as validate_sk

        C.require(
            validate_sk(receipt_activation, day=dt.date.fromisoformat(receipt["race_date"])) is not None,
            "SOURCE_HEAD_NOT_QUALIFIED",
        )
    else:
        C.require(head is not None and head_quality(receipt_quality, head) == "PASS", "SOURCE_HEAD_NOT_QUALIFIED")
    if head == "winB50":
        validate_blend(
            receipt_activation,
            fallback_quality(receipt_quality),
            day=dt.date.fromisoformat(receipt["race_date"]),
        )
    if head == "winCLR":
        validate_clr(
            receipt_activation,
            receipt_quality,
            day=dt.date.fromisoformat(receipt["race_date"]),
        )
    C.require(marker.get("written") == len(rows), "SOURCE_COMMIT_FIELD_INCOMPLETE")
    predictions = receipt.get("predictions", [])
    fields = receipt.get("field", [])

    def keys(r):
        return (str(r["race_id"]), str(r["horse_id"]), int(r["horse_number"]))

    stored = {(r.race_id, r.horse_id, int(r.horse_number)): r for r in rows}
    C.require(
        len(stored) == len(rows) == len(predictions) == len(fields)
        and set(stored) == {keys(r) for r in predictions} == {keys(r) for r in fields},
        "SOURCE_RECEIPT_FIELD_DIFFERS",
    )
    by_field = {keys(r): r for r in fields}
    for prediction in predictions:
        row = stored[keys(prediction)]
        field = by_field[keys(prediction)]
        C.require(
            0 < float(row.win_prob) < 1
            and abs(float(row.win_prob) - float(prediction["p_raw"])) <= 1e-12
            and float(row.odds_used)
            == float(prediction["odds"])
            == float(field["odds_used"])
            and abs(float(row.expected_return) - float(prediction["expected_return"]))
            <= 1e-12
            and abs(
                float(row.expected_return) - float(row.win_prob) * float(row.odds_used)
            )
            <= 1e-12
            and _time(row.odds_observed_at) == _time(field["odds_observed_at"])
            and _time(row.computed_at) == _time(receipt["computed_at"])
            and row.result_pending_at_compute is True
            and row.logic_version == "native180:" + receipt["binding_sha"],
            "SOURCE_STORED_VALUES_DIFFER",
        )
    if bound is not None:
        # The settings this prediction was computed under, for head_display210.
        bound.update(activation=receipt_activation, quality=receipt_quality)
    return receipt


def _head_record(receipt, activation, quality):
    """``activation`` and ``quality`` are the ones the receipt was computed under."""
    horses, count, complete, inconsistent = {}, 0, 0, False
    states = head_display210.receipt_head_states(receipt, activation, quality)
    reason = head_display210.reason(states)
    for row in receipt["predictions"]:
        a, b = row.get("p_top2_raw"), row.get("p_top3_raw")
        a = a if states["top2"][0] else None
        b = b if states["top3"][0] else None
        inconsistent |= (
            (a is not None and not 0 <= row["p_raw"] <= a <= 1)
            or (b is not None and not 0 <= row["p_raw"] <= b <= 1)
            or (a is not None and b is not None and a > b)
        )
        count += int(a is not None or b is not None)
        complete += int(a is not None and b is not None)
        horses[row["horse_id"]] = {
            "top2_prob": a,
            "top3_prob": b,
            "heads_reason": reason,
        }
    if inconsistent:
        horses = {
            hid: dict(
                top2_prob=None,
                top3_prob=None,
                heads_reason="inconsistent_probabilities",
            )
            for hid in horses
        }
        count = complete = 0
        reason = "inconsistent_probabilities"
    if reason == head_display210.AUTHORIZED_REASON and not any(
        v["top2_prob"] is not None for v in horses.values()
    ):
        # Authorized, but the computation stored no top2 for this race: never "shown by choice".
        # With top3 stored, top2 alone was withheld (it broke the order); otherwise nothing is.
        reason = head_display210.AUTHORIZED_ORDER_REASON if count else None
        horses = {
            hid: {**v, "heads_reason": reason or "native_heads_unavailable"}
            for hid, v in horses.items()
        }
    return {
        "info": {
            "status": "available"
            if complete == len(horses)
            else "partial"
            if count
            else "unavailable",
            "model_version": "native180-independent-place-v1",
            "reason": reason if count else reason or "native_heads_unavailable",
            "activation_sha256": receipt["activation_sha"],
            "computed_at": receipt["computed_at"],
        },
        "horses": horses,
    }


def current_entry_keys(session, race_id):
    return set(
        session.execute(
            select(RaceHorse.horse_id, RaceHorse.horse_number).where(
                RaceHorse.race_id == race_id,
                RaceHorse.entry_status == EntryStatus.STARTED,
            )
        ).all()
    )


def _source_race_snapshot(race, session, *, policy):
    """No old prediction version is consulted, even when all native inputs are missing."""
    had_rows = False
    try:
        activation, quality, config_sha = read_activation(policy, race.race_date)
        candidates = [
            market_ev_rows(session, race.race_id, model_version=version)
            for version in C.MODEL_VERSIONS.values()
        ]
        candidates = [group for group in candidates if group]
        had_rows = bool(candidates)
        C.require(bool(candidates), "NATIVE_PREDICTION_NOT_COMPUTED")
        rows = max(candidates, key=lambda group: max(r.computed_at for r in group))
        bound = {}
        receipt = verified_receipt(
            rows,
            activation=activation,
            quality=quality,
            activation_file_sha=config_sha,
            policy=policy,
            bound=bound,
        )
        C.require(
            receipt.get("race_date") == race.race_date.isoformat(),
            "SOURCE_RECEIPT_DATE_DIFFERS",
        )
        current = started_win_odds_by_horse(session, race.race_id)
        C.require(
            {(r.horse_id, r.horse_number) for r in rows}
            == current_entry_keys(session, race.race_id),
            "NATIVE_CURRENT_FIELD_CHANGED",
        )
        C.require(
            all(
                value is not None and math.isfinite(float(value)) and float(value) >= 1
                for value in current.values()
            ),
            "NATIVE_CURRENT_ODDS_INVALID",
        )
        head_record = _head_record(receipt, bound["activation"], bound["quality"])
        response = build_market_ev(
            race.race_id,
            rows,
            current,
            race_date=race.race_date,
            independent_head_record=head_record,
        )
        info = ExclusiveSourceInfo(
            status="exclusive",
            effective_model_version=rows[0].model_version,
            history_through=activation["history_watermark"]["verified_through"],
        )
        if response.status == "available":
            payload = response.model_dump()
            # Native heads have separate preregistered quality gates; keep approved raw
            # values even when the other head is unavailable. Legacy pair rules stay intact.
            payload["horses"] = [
                horse.model_copy(update=head_record["horses"][horse.horse_id])
                for horse in response.horses
            ]
            return SourceMarketEvAvailable(**payload, source=info), had_rows
        return SourceMarketEvUnavailable(**response.model_dump(), source=info), had_rows
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as error:
        reason = (
            str(error)
            if isinstance(error, C.SourceNotReady)
            and str(error) in _PUBLIC_REASON_CODES
            else "SOURCE_INPUT_OR_RECEIPT_NOT_READY"
        )
        return SourceMarketEvUnavailable(
            status="unavailable",
            race_id=race.race_id,
            reason="source_unavailable",
            threshold=MARKET_EV_THRESHOLD,
            source=ExclusiveSourceInfo(status="unavailable", reason=reason),
        ), had_rows


def source_race(race, session, *, policy):
    return _source_race_snapshot(race, session, policy=policy)[0]


@router.get(
    "/races/{race_id}/market-ev",
    response_model=SourceMarketEvResponse,
    tags=["market-ev"],
)
def race_market_ev(race_id: str, session: Annotated[Session, Depends(get_session)]):
    if not legacy._RACE_ID.fullmatch(race_id):
        return legacy._err(422, "invalid_race_id", "race_id must be 12 digits")
    race = get_race(session, race_id)
    if race is None:
        return legacy._err(404, "race_not_found", f"race {race_id} not found")
    try:
        policy, mode = runtime_policy()
        if mode and race.race_date < archive_fence(policy):
            return archived_response(legacy.race_market_ev(race_id, session))
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return SourceMarketEvUnavailable(
            status="unavailable",
            race_id=race_id,
            reason="source_unavailable",
            threshold=MARKET_EV_THRESHOLD,
            source=ExclusiveSourceInfo(
                status="unavailable", reason="SOURCE_POLICY_NOT_READY"
            ),
        )
    return (
        source_race(race, session, policy=policy)
        if mode
        else legacy.race_market_ev(race_id, session)
    )


@router.get(
    "/market-ev/day", response_model=SourceMarketEvDayResponse, tags=["market-ev"]
)
def market_ev_day(date: dt.date, session: Annotated[Session, Depends(get_session)]):
    try:
        policy, mode = runtime_policy()
        if mode and date < archive_fence(policy):
            return archived_response(legacy.market_ev_day(date, session))
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return SourceMarketEvDayResponse(
            date=date,
            model_version="native180-unavailable",
            threshold=MARKET_EV_THRESHOLD,
            mix_threshold=market_mix.MIX_EV_THRESHOLD,
            n_races=len(races_on_date(session, date)),
            n_computed=0,
            n_available=0,
            items=[],
            source=ExclusiveSourceInfo(
                status="unavailable", reason="SOURCE_POLICY_NOT_READY"
            ),
        )
    if not mode:
        return legacy.market_ev_day(date, session)
    races = races_on_date(session, date)
    snapshots = [
        (race, *_source_race_snapshot(race, session, policy=policy)) for race in races
    ]
    result_ids = race_ids_with_results(
        session, [race.race_id for race, _, had_rows in snapshots if had_rows]
    )
    items, versions = [], set()
    info = ExclusiveSourceInfo(
        status="unavailable", reason="NATIVE_PREDICTION_NOT_COMPUTED"
    )
    for race, response, had_rows in snapshots:
        if not had_rows:
            if not items:
                info = response.source
            continue
        common = dict(
            race_id=race.race_id,
            venue_code=race.venue_code,
            race_number=race.race_number,
            post_time=race.post_time,
            has_results=race.race_id in result_ids,
        )
        if response.status == "available":
            versions = versions | {response.model_version}
            info = response.source
            items.append(
                SourceMarketEvDayItem(
                    **common,
                    model_version=response.model_version,
                    status="available",
                    reason=None,
                    computed_at=response.computed_at,
                    odds_observed_at=response.odds_observed_at,
                    odds_changed_after_compute=response.odds_changed_after_compute,
                    result_pending_at_compute=response.result_pending_at_compute,
                    n_horses=len(response.horses),
                    n_exceeds_threshold=sum(
                        h.exceeds_threshold for h in response.horses
                    ),
                    mix_status=response.mix.status,
                    n_exceeds_mix_threshold=sum(
                        bool(h.exceeds_mix_threshold) for h in response.horses
                    )
                    if response.mix.status == "available"
                    else None,
                )
            )
        else:
            items.append(
                SourceMarketEvDayItem(
                    **common,
                    status="unavailable",
                    reason=response.reason
                    if response.reason != "not_computed"
                    else "source_unavailable",
                    computed_at=None,
                    odds_observed_at=None,
                    odds_changed_after_compute=None,
                    result_pending_at_compute=None,
                    n_horses=None,
                    n_exceeds_threshold=None,
                    mix_status=None,
                    n_exceeds_mix_threshold=None,
                )
            )
    if len(versions) > 1:
        info = info.model_copy(update={"effective_model_version": None})
    return SourceMarketEvDayResponse(
        date=date,
        model_version=next(iter(versions))
        if len(versions) == 1
        else "native180-mixed"
        if versions
        else "native180-unavailable",
        threshold=MARKET_EV_THRESHOLD,
        mix_threshold=market_mix.MIX_EV_THRESHOLD,
        n_races=len(races),
        n_computed=len(items),
        n_available=sum(i.status == "available" for i in items),
        items=items,
        source=info,
    )


@router.get(
    "/market-ev/prospective",
    response_model=MarketEvProspectiveResponse,
    tags=["market-ev"],
)
def market_ev_prospective(session: Annotated[Session, Depends(get_session)]):
    # This endpoint remains an explicitly versioned historical V5 tally; no new fits/inputs.
    return legacy.market_ev_prospective(session)
