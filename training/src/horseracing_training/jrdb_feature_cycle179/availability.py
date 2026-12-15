"""Pure edition/time selection for the research-only JRDB feature sidecar.

Publication schedules, receipt timestamps, and hypothetical historical availability
are deliberately different fields. No database, network, or production registry access.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from .records import ContractError, aware_utc, canonical_frame_sha

JST = ZoneInfo("Asia/Tokyo")
MODES = ("point_in_time", "historical_revised")
ORIGINAL_EVIDENCE = frozenset({"ORIGINAL_OBSERVED", "ORIGINAL_PUBLICATION_PROVEN"})
ALL_EVIDENCE = ORIGINAL_EVIDENCE | {"HISTORICAL_REVISED", "UNKNOWN"}


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (Mapping, list, tuple)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _date(value: str | dt.date | dt.datetime) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.astimezone(JST).date() if value.tzinfo else value.date()
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError) as exc:
        raise ContractError("valid race date required") from exc


def morning_cutoff(day: str | dt.date) -> dt.datetime:
    return dt.datetime.combine(_date(day), dt.time(9), JST).astimezone(dt.UTC)


def operational_available_at(observation: Mapping[str, Any]) -> dt.datetime | None:
    """The latest proved dependency, never a guessed original publication time."""
    observed = observation.get("observed_at")
    ready = observation.get("ready_at", observation.get("processing_completed_at"))
    if is_missing(observed) or is_missing(ready):
        return None
    values = [aware_utc(observed), aware_utc(ready)]
    published = observation.get("published_proven_at")
    if not is_missing(published):
        values.append(aware_utc(published))
    return max(values)


@dataclass(frozen=True)
class AvailabilityDecision:
    eligible: bool
    reason: str
    available_at: dt.datetime | None = None
    proxy: bool = False


def eligible_observation(
    observation: Mapping[str, Any], cutoff: dt.datetime | str, *, mode: str = "point_in_time"
) -> AvailabilityDecision:
    if mode not in MODES:
        raise ContractError("unknown evidence mode")
    cutoff = aware_utc(cutoff)
    evidence = observation.get("evidence_class", "UNKNOWN")
    if evidence not in ALL_EVIDENCE:
        return AvailabilityDecision(False, "UNKNOWN_EVIDENCE_CLASS")
    if mode == "historical_revised" and evidence in {"HISTORICAL_REVISED", "UNKNOWN"}:
        assumed = observation.get("assumed_available_at")
        if is_missing(assumed):
            return AvailabilityDecision(False, "NO_ASSUMED_AVAILABILITY", proxy=True)
        at = aware_utc(assumed)
        return AvailabilityDecision(
            at <= cutoff, "HISTORICAL_PROXY" if at <= cutoff else "DELAYED", at, True
        )
    if evidence not in ORIGINAL_EVIDENCE:
        return AvailabilityDecision(False, "UNPROVEN_ORIGINAL")
    if evidence == "ORIGINAL_PUBLICATION_PROVEN" and (
        is_missing(observation.get("published_proven_at"))
        or is_missing(observation.get("publication_evidence_id"))
    ):
        return AvailabilityDecision(False, "NO_PUBLICATION_PROOF")
    at = operational_available_at(observation)
    if at is None:
        return AvailabilityDecision(False, "NO_OBSERVATION")
    return AvailabilityDecision(at <= cutoff, "AVAILABLE" if at <= cutoff else "DELAYED", at)


@dataclass(frozen=True)
class ObservationSelection:
    frame: pd.DataFrame
    audit: dict[str, Any]


def select_observations(
    observations: pd.DataFrame, cutoff: dt.datetime | str, *, mode: str = "point_in_time"
) -> ObservationSelection:
    """Select an eligible edition per race/number/kind; equal-time conflicts fail closed."""
    cutoff = aware_utc(cutoff)
    if mode not in MODES:
        raise ContractError("unknown evidence mode")
    audit: Counter = Counter(
        total=len(observations), eligible=0, ineligible=0, ambiguous_versions=0, selected=0
    )
    if observations.empty:
        return ObservationSelection(observations.copy(), dict(audit))
    required = {"kind", "race_id", "horse_number"}
    if not required.issubset(observations):
        raise ContractError("observation kind/race/horse-number keys required")
    eligible = []
    for position, row in enumerate(observations.to_dict("records")):
        decision = eligible_observation(row, cutoff, mode=mode)
        if not decision.eligible:
            audit["ineligible"] += 1
            audit[decision.reason] += 1
            continue
        audit["eligible"] += 1
        eligible.append((position, row, decision.available_at))
    groups: dict[tuple, list] = {}
    for item in eligible:
        _, row, _ = item
        key = (str(row["race_id"]), int(row["horse_number"]), str(row["kind"]).upper())
        groups.setdefault(key, []).append(item)
    selected_positions = []
    for members in groups.values():
        rank_values = [x[1].get("edition_order") for x in members]
        if all(not is_missing(v) for v in rank_values):
            rank = max(float(v) for v in rank_values)
            members = [m for m in members if float(m[1]["edition_order"]) == rank]
        latest = max(x[2] for x in members)
        candidates = [x for x in members if x[2] == latest]
        signatures = set()
        for _, row, _ in candidates:
            values = row.get("validated_values", row.get("values", {}))
            values = values if isinstance(values, Mapping) else {}
            signatures.add(canonical_frame_sha(pd.DataFrame([dict(values)])))
        if len(signatures) > 1:
            audit["ambiguous_versions"] += 1
            continue
        selected = min(candidates, key=lambda x: str(x[1].get("observation_id", x[0])))
        selected_positions.append(selected[0])
    result = observations.iloc[sorted(selected_positions)].copy().reset_index(drop=True)
    audit["selected"] = len(result)
    return ObservationSelection(result, dict(audit))
