"""Frozen research feature recipes; no labels, database, or scrape dependency.

Callers provide canonical bound observations. Receipt/time eligibility is checked
again here so training and shadow inference use the same conservative builder.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .availability import (
    _date,
    eligible_observation,
    is_missing,
    morning_cutoff,
    select_observations,
)
from .binding import COURSE_FLAGS, semantic_validate
from .records import ContractError, aware_utc, canonical_frame_sha, identity_sha, require_sha

PREFIX = "jrdb179_"
_SUFFIXES = {
    "T1": (
        "workout_days",
        "reps",
        "furlongs",
        "paired_age",
        "weekday",
        "course",
        "work_kind",
        "work_state",
        "rider",
        "paired_result",
        "paired_kind",
        "paired_class",
    ),
    "T2": (
        "workout_index",
        "finish_index",
        "week_before_index",
        "workout_minus_week_before",
        *COURSE_FLAGS,
        "training_type",
        "course_type",
        "distance_type",
        "focus_type",
        "quantity_grade",
        "finish_change_code",
    ),
    "M1": (
        "starts_since_entry",
        "stable_days",
        "provided_stable_days",
        "second_in_stable",
        "stable_days_x_rest56",
        "rest_reason",
    ),
    "M2": (
        "facility_name",
        "transport_code",
        "facility_changed",
        "transport_changed",
        "facility_changed_x_rest56",
    ),
    "E1": ("blinker_code", "blinker_first", "blinker_rewear"),
}
GROUP_FEATURES = {group: tuple(PREFIX + x for x in names) for group, names in _SUFFIXES.items()}
_CATEGORY_SUFFIXES = (
    "weekday",
    "course",
    "work_kind",
    "work_state",
    "rider",
    "paired_result",
    "paired_kind",
    "paired_class",
    "training_type",
    "course_type",
    "distance_type",
    "focus_type",
    "quantity_grade",
    "finish_change_code",
    "rest_reason",
    "facility_name",
    "transport_code",
    "blinker_code",
)
CATEGORICAL_FEATURES = tuple(PREFIX + x for x in _CATEGORY_SUFFIXES)
GROUP_SOURCE = {"T1": "CHA", "T2": "CYB", "M1": "KYI", "M2": "KYI", "E1": "KYI"}
ALL_FEATURES = tuple(x for columns in GROUP_FEATURES.values() for x in columns)
SCHEMA_VERSION = "jrdb179-features-v1-no-cha-clocks"
SCHEMA_SHA = identity_sha(
    {
        "version": SCHEMA_VERSION,
        "groups": GROUP_FEATURES,
        "categories": CATEGORICAL_FEATURES,
        "cutoff_jst": "09:00",
        "facility_train_min_count": 50,
        "prior_days": 365,
        "rest_days": 56,
        "cha_clocks_allowed": False,
    }
)


def normalize_facility(value: Any) -> str | float:
    if is_missing(value):
        return np.nan
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()) or np.nan


def fit_facility_dictionary(values: pd.Series | Sequence, *, min_count: int = 50) -> dict[str, Any]:
    if min_count < 1:
        raise ContractError("positive facility frequency required")
    counts = Counter(x for x in (normalize_facility(v) for v in values) if not is_missing(x))
    return {
        "version": 1,
        "min_count": int(min_count),
        "known": sorted(counts),
        "frequent": sorted(x for x, count in counts.items() if count >= min_count),
    }


def transform_facility(values: pd.Series | Sequence, dictionary: Mapping[str, Any]) -> pd.Series:
    if dictionary.get("version") != 1:
        raise ContractError("unsupported facility dictionary")
    known, frequent = set(dictionary["known"]), set(dictionary["frequent"])
    if not frequent.issubset(known):
        raise ContractError("facility dictionary inconsistent")
    source = values if isinstance(values, pd.Series) else pd.Series(values)
    output = []
    for raw in source:
        value = normalize_facility(raw)
        output.append(
            np.nan
            if is_missing(value) or value not in known
            else value
            if value in frequent
            else "__RARE__"
        )
    return pd.Series(output, index=source.index, dtype=object)


def _values(row: Mapping[str, Any]) -> dict[str, Any]:
    value = row.get("validated_values", row.get("values"))
    if not isinstance(value, Mapping):
        value = row
    values, _ = semantic_validate(str(row["kind"]), value)
    permissions = row.get("field_permissions", {})
    if isinstance(permissions, Mapping):
        for name, permission in permissions.items():
            if permission in {"UNVERIFIED", "FORBIDDEN", "INVALID"}:
                values[name] = np.nan
    return values


def _float(value: Any) -> float:
    if is_missing(value):
        return np.nan
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _index_audit_proven(row: Mapping[str, Any]) -> bool:
    if row.get("component_audited") is not True or row.get("revision_verified") is not True:
        return False
    try:
        require_sha(row.get("index_component_audit_sha", ""))
        require_sha(row.get("index_revision_audit_sha", ""))
    except (ContractError, TypeError):
        return False
    return True


def _bounded_days(day: dt.date, date_value: Any, upper: int) -> float:
    if is_missing(date_value):
        return np.nan
    try:
        gap = (day - _date(date_value)).days
    except (TypeError, ValueError):
        return np.nan
    return float(gap) if 0 <= gap <= upper else np.nan


def _rest56(row: Mapping[str, Any]) -> float:
    days = _float(row.get("days_since_last"))
    return float(days >= 56) if np.isfinite(days) and days >= 0 else np.nan


def _same_definition(current: Mapping[str, Any], previous: Mapping[str, Any]) -> bool:
    if not any(
        not is_missing(current.get(k)) and not is_missing(previous.get(k))
        for k in ("definition_sha", "layout_sha")
    ):
        return False
    for key in ("definition_sha", "layout_sha", "codebook_sha"):
        a, b = current.get(key), previous.get(key)
        if not is_missing(a) or not is_missing(b):
            if is_missing(a) or is_missing(b) or str(a) != str(b):
                return False
    return True


@dataclass(frozen=True)
class FeatureBuildResult:
    frame: pd.DataFrame
    audit: dict[str, Any]
    schema_sha: str = SCHEMA_SHA


def build_features(
    base_rows: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    groups: Sequence[str] = tuple(GROUP_FEATURES),
    mode: str = "point_in_time",
    facility_dictionary: Mapping[str, Any] | None = None,
) -> FeatureBuildResult:
    groups = tuple(groups)
    if len(set(groups)) != len(groups) or any(group not in GROUP_FEATURES for group in groups):
        raise ContractError("unique registered feature groups required")
    if mode not in {"point_in_time", "historical_revised"}:
        raise ContractError("unknown evidence mode")
    required = {"race_id", "horse_id", "horse_number", "race_date"}
    if not required.issubset(base_rows):
        raise ContractError("base feature keys/date required")
    if (
        base_rows.duplicated(["race_id", "horse_id"]).any()
        or base_rows.duplicated(["race_id", "horse_number"]).any()
    ):
        raise ContractError("base field keys must be unique")
    frame = base_rows.copy().reset_index(drop=True)
    if any(str(x).startswith(PREFIX) for x in frame.columns):
        raise ContractError("base rows already contain research features")
    columns = tuple(x for group in groups for x in GROUP_FEATURES[group])
    buffers = {name: [] for name in columns}
    audit: Counter = Counter(
        base_rows=len(frame),
        observations=len(observations),
        missing_horses=0,
        delayed=0,
        ambiguous_versions=0,
        unproven_indices=0,
    )
    obs_by_key: dict[tuple, list[dict]] = {}
    history: dict[str, list[dict]] = {}
    used_ids: set[str] = set()
    missing_source_id = False
    for raw in observations.to_dict("records"):
        if any(is_missing(raw.get(key)) for key in ("kind", "race_id", "horse_id", "horse_number")):
            audit["unbound_observations"] += 1
            continue
        row = dict(raw)
        row["kind"] = str(row["kind"]).upper()
        key = (str(row["race_id"]), str(row["horse_id"]), row["kind"])
        obs_by_key.setdefault(key, []).append(row)
        if row["kind"] == "KYI" and not is_missing(row.get("race_date")):
            history.setdefault(str(row["horse_id"]), []).append(row)
    iteration_columns = ["race_id", "horse_id", "horse_number", "race_date"]
    if "days_since_last" in frame:
        iteration_columns.append("days_since_last")
    for values in frame[iteration_columns].itertuples(index=False, name=None):
        base = dict(zip(iteration_columns, values, strict=True))
        day = _date(base["race_date"])
        cutoff = morning_cutoff(day)
        selected: dict[str, dict] = {}
        for kind in dict.fromkeys(GROUP_SOURCE[group] for group in groups):
            candidates = obs_by_key.get((str(base["race_id"]), str(base["horse_id"]), kind), [])
            candidates = [
                x
                for x in candidates
                if _float(x.get("horse_number")) == _float(base["horse_number"])
            ]
            if not candidates:
                continue
            if len(candidates) == 1:
                decision = eligible_observation(candidates[0], cutoff, mode=mode)
                if decision.eligible:
                    selected[kind] = candidates[0]
                elif decision.reason == "DELAYED":
                    audit["delayed"] += 1
            else:
                result = select_observations(pd.DataFrame(candidates), cutoff, mode=mode)
                audit["delayed"] += result.audit.get("DELAYED", 0)
                audit["ambiguous_versions"] += result.audit.get("ambiguous_versions", 0)
                if not result.frame.empty:
                    selected[kind] = result.frame.iloc[0].to_dict()
        if not selected:
            audit["missing_horses"] += 1
        out: dict[str, Any] = {}
        previous_used = None
        if "T1" in groups and "CHA" in selected:
            v = _values(selected["CHA"])
            out.update({name: v.get(name, np.nan) for name in _SUFFIXES["T1"]})
            out["workout_days"] = _bounded_days(day, v.get("workout_date"), 60)
            if not is_missing(v.get("workout_date")) and is_missing(out["workout_days"]):
                audit["invalid_workout_days"] += 1
        if "T2" in groups and "CYB" in selected:
            row = selected["CYB"]
            v = _values(row)
            out.update({name: v.get(name, np.nan) for name in _SUFFIXES["T2"]})
            index_allowed = mode == "historical_revised" or _index_audit_proven(row)
            if not index_allowed:
                audit["unproven_indices"] += 1
                for name in ("workout_index", "finish_index", "week_before_index"):
                    out[name] = np.nan
            a, b = _float(out.get("workout_index")), _float(out.get("week_before_index"))
            out["workout_minus_week_before"] = (
                a - b if np.isfinite(a) and np.isfinite(b) else np.nan
            )
        if "KYI" in selected:
            current = selected["KYI"]
            v = _values(current)
            rest = _rest56(base)
            if "M1" in groups:
                starts = _float(v.get("starts_since_entry"))
                stable_days = _bounded_days(day, v.get("entry_date"), 730)
                if not is_missing(v.get("entry_date")) and is_missing(stable_days):
                    audit["invalid_stable_days"] += 1
                out.update(
                    starts_since_entry=starts,
                    stable_days=stable_days,
                    provided_stable_days=v.get("provided_stable_days", np.nan),
                    second_in_stable=float(starts == 2) if np.isfinite(starts) else np.nan,
                    stable_days_x_rest56=stable_days * rest,
                    rest_reason=v.get("rest_reason", np.nan),
                )
            if "M2" in groups:
                facility = normalize_facility(v.get("facility_name"))
                transport = v.get("transport_code", np.nan)
                out.update(facility_name=facility, transport_code=transport)
                possible = []
                for prior in history.get(str(base["horse_id"]), []):
                    prior_day = _date(prior["race_date"])
                    if 0 < (day - prior_day).days <= 365:
                        possible.append((prior_day, prior))
                prev = None
                if possible:
                    prior_day = max(item[0] for item in possible)
                    rows = [x for d, x in possible if d == prior_day]
                    # Fix the actual preceding run BEFORE availability/definition checks.
                    # A late or missing immediately preceding run cannot fall back to an older run.
                    expected_gap = _float(base.get("days_since_last"))
                    gap_matches = (
                        np.isfinite(expected_gap) and expected_gap == (day - prior_day).days
                    )
                    if gap_matches and len({str(x["race_id"]) for x in rows}) == 1:
                        prior = None
                        if len(rows) == 1:
                            if eligible_observation(rows[0], cutoff, mode=mode).eligible:
                                prior = rows[0]
                        else:
                            chosen = select_observations(pd.DataFrame(rows), cutoff, mode=mode)
                            if len(chosen.frame) == 1:
                                prior = chosen.frame.iloc[0].to_dict()
                        if prior is not None and _same_definition(current, prior):
                            prev = _values(prior)
                            previous_used = prior
                        else:
                            audit["previous_run_unavailable_or_unproven"] += 1
                    else:
                        audit["previous_run_unresolved"] += 1
                for name, current_value in (("facility", facility), ("transport", transport)):
                    previous_value = (
                        prev.get("facility_name" if name == "facility" else "transport_code")
                        if prev
                        else np.nan
                    )
                    if name == "facility":
                        previous_value = normalize_facility(previous_value)
                    out[f"{name}_changed"] = (
                        float(current_value != previous_value)
                        if not is_missing(current_value) and not is_missing(previous_value)
                        else np.nan
                    )
                out["facility_changed_x_rest56"] = _float(out["facility_changed"]) * rest
            if "E1" in groups:
                code = v.get("blinker_code", np.nan)
                out.update(
                    blinker_code=code,
                    blinker_first=float(code == "1") if not is_missing(code) else np.nan,
                    blinker_rewear=float(code == "2") if not is_missing(code) else np.nan,
                )
        for kind, selected_row in selected.items():
            observation_id = selected_row.get("observation_id")
            contributes = any(
                not is_missing(out.get(suffix))
                for group in groups
                if GROUP_SOURCE[group] == kind
                for suffix in _SUFFIXES[group]
            )
            if is_missing(observation_id):
                missing_source_id |= contributes
            else:
                used_ids.add(str(observation_id))
        if previous_used is not None and any(
            not is_missing(out.get(name)) for name in ("facility_changed", "transport_changed")
        ):
            if is_missing(previous_used.get("observation_id")):
                missing_source_id = True
            else:
                used_ids.add(str(previous_used["observation_id"]))
        for name in columns:
            buffers[name].append(out.get(name[len(PREFIX) :], np.nan))
    for name, values in buffers.items():
        frame[name] = pd.Series(values, dtype=object if name in CATEGORICAL_FEATURES else float)
    if "M2" in groups and facility_dictionary is not None:
        frame[PREFIX + "facility_name"] = transform_facility(
            frame[PREFIX + "facility_name"], facility_dictionary
        )
    schema = identity_sha({"base_schema": SCHEMA_SHA, "groups": groups, "feature_order": columns})
    final_audit = dict(audit)
    final_audit["used_observation_ids"] = sorted(used_ids)
    final_audit["missing_source_id"] = missing_source_id
    return FeatureBuildResult(frame, final_audit, schema)


@dataclass(frozen=True)
class MorningFreeze:
    day: dt.date
    cutoff_at: dt.datetime
    completed_at: dt.datetime
    mode: str
    frame: pd.DataFrame
    semantic_sha: str
    schema_sha: str
    audit: dict[str, Any]
    started_at: dt.datetime | None = None
    eligible: bool = False
    builder_sha: str = ""
    source_observation_sha: str = ""


def _builder_sha() -> str:
    package = Path(__file__).parent
    return identity_sha(
        {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ("features.py", "availability.py", "binding.py")
        }
    )


def _freeze_semantic_payload(day, cutoff, schema_sha, mode, frame, builder_sha, source_sha):
    return {
        "day": day.isoformat(),
        "cutoff_at": cutoff,
        "schema_sha": schema_sha,
        "mode": mode,
        "frame_sha": canonical_frame_sha(frame),
        "builder_sha": builder_sha,
        "source_observation_sha": source_sha,
    }


def make_morning_freeze(
    base_rows: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    day: str | dt.date,
    groups: Sequence[str] = tuple(GROUP_FEATURES),
    mode: str = "point_in_time",
    started_at: dt.datetime | str | None = None,
    completed_at: dt.datetime | str | None = None,
) -> MorningFreeze:
    day = _date(day)
    cutoff = morning_cutoff(day)
    completed = aware_utc(completed_at or dt.datetime.now(dt.UTC))
    started = aware_utc(started_at) if started_at is not None else None
    if started is not None and completed < started:
        raise ContractError("freeze completion precedes start")
    if any(_date(x) != day for x in base_rows["race_date"]):
        raise ContractError("morning freeze must contain exactly the target date")
    result = build_features(base_rows, observations, groups=groups, mode=mode)
    keys = ["race_id", "horse_id", "horse_number", "race_date"]
    columns = [*keys, *(x for group in groups for x in GROUP_FEATURES[group])]
    frame = result.frame[columns].copy()
    frame["race_date"] = frame["race_date"].map(lambda x: _date(x).isoformat())
    builder_sha = _builder_sha()
    source_sha = identity_sha(result.audit["used_observation_ids"])
    semantic = identity_sha(
        _freeze_semantic_payload(
            day, cutoff, result.schema_sha, mode, frame, builder_sha, source_sha
        )
    )
    audit = dict(result.audit)
    audit["status"] = (
        "UNRECORDED_START"
        if started is None
        else "LATE_START"
        if started > cutoff
        else "NO_OBSERVATION"
        if not audit["used_observation_ids"]
        else "UNPROVEN_SOURCE"
        if audit["missing_source_id"]
        else "SEALED"
    )
    audit["start_time_recorded"] = started is not None
    if mode != "point_in_time":
        audit["status"] = "HISTORICAL_PROXY"
    eligible = (
        mode == "point_in_time"
        and started is not None
        and started <= cutoff
        and not audit["missing_source_id"]
    )
    freeze = MorningFreeze(
        day,
        cutoff,
        completed,
        mode,
        frame,
        semantic,
        result.schema_sha,
        audit,
        started,
        eligible,
        builder_sha,
        source_sha,
    )
    validate_morning_freeze(freeze)
    return freeze


def validate_morning_freeze(freeze: MorningFreeze) -> None:
    aware_utc(freeze.cutoff_at)
    aware_utc(freeze.completed_at)
    if freeze.started_at is not None:
        aware_utc(freeze.started_at)
    keys = ("race_id", "horse_id", "horse_number", "race_date")
    if not set(keys).issubset(freeze.frame):
        raise ContractError("morning field keys missing")
    if set(freeze.frame) - set(keys) - set(ALL_FEATURES):
        raise ContractError("morning frame contains unregistered columns")
    active_groups = [g for g, names in GROUP_FEATURES.items() if set(names) & set(freeze.frame)]
    for group in active_groups:
        if not set(GROUP_FEATURES[group]).issubset(freeze.frame):
            raise ContractError("morning feature group is incomplete")
    active_groups.sort(
        key=lambda g: min(freeze.frame.columns.get_loc(x) for x in GROUP_FEATURES[g])
    )
    feature_order = tuple(x for group in active_groups for x in GROUP_FEATURES[group])
    schema = identity_sha(
        {"base_schema": SCHEMA_SHA, "groups": tuple(active_groups), "feature_order": feature_order}
    )
    if freeze.schema_sha != schema:
        raise ContractError("morning feature schema differs from registered groups")
    if freeze.mode not in {"point_in_time", "historical_revised"}:
        raise ContractError("unknown morning evidence mode")
    if freeze.cutoff_at != morning_cutoff(freeze.day):
        raise ContractError("morning cutoff differs from registered 09:00")
    if freeze.started_at is not None and freeze.completed_at < freeze.started_at:
        raise ContractError("freeze completion precedes start")
    if any(_date(x) != freeze.day for x in freeze.frame["race_date"]):
        raise ContractError("morning frame date mismatch")
    if (
        freeze.frame.duplicated(["race_id", "horse_id"]).any()
        or freeze.frame.duplicated(["race_id", "horse_number"]).any()
    ):
        raise ContractError("morning field keys not unique")
    expected_eligible = (
        freeze.mode == "point_in_time"
        and freeze.started_at is not None
        and freeze.started_at <= freeze.cutoff_at
        and freeze.audit.get("missing_source_id") is False
    )
    if type(freeze.eligible) is not bool or freeze.eligible != expected_eligible:
        raise ContractError("morning eligibility differs from recorded timestamps/source")
    if freeze.source_observation_sha != identity_sha(freeze.audit.get("used_observation_ids", [])):
        raise ContractError("morning observation lineage hash mismatch")
    require_sha(freeze.builder_sha)
    require_sha(freeze.source_observation_sha)
    semantic = identity_sha(
        _freeze_semantic_payload(
            freeze.day,
            freeze.cutoff_at,
            freeze.schema_sha,
            freeze.mode,
            freeze.frame,
            freeze.builder_sha,
            freeze.source_observation_sha,
        )
    )
    if semantic != freeze.semantic_sha:
        raise ContractError("morning freeze semantic hash mismatch")


def save_morning_freeze(freeze: MorningFreeze, store: Any) -> str:
    validate_morning_freeze(freeze)
    relative = f"morning/{freeze.day.isoformat()}/{freeze.semantic_sha}"
    frame_path = f"{relative}/features.parquet"
    manifest_path = f"{relative}/manifest.json"
    if store.path(manifest_path).exists():
        existing = load_morning_freeze(store, manifest_path)
        if existing.semantic_sha != freeze.semantic_sha:
            raise ContractError("morning freeze identity conflict")
        return manifest_path
    store.write_parquet(frame_path, freeze.frame)
    store.write_json(
        manifest_path,
        {
            "version": 1,
            "day": freeze.day.isoformat(),
            "cutoff_at": freeze.cutoff_at,
            "started_at": freeze.started_at,
            "completed_at": freeze.completed_at,
            "mode": freeze.mode,
            "semantic_sha": freeze.semantic_sha,
            "schema_sha": freeze.schema_sha,
            "frame_path": frame_path,
            "frame_sha": canonical_frame_sha(freeze.frame),
            "audit": freeze.audit,
            "eligible": freeze.eligible,
            "builder_sha": freeze.builder_sha,
            "source_observation_sha": freeze.source_observation_sha,
        },
    )
    return manifest_path


def load_morning_freeze(store: Any, path: str) -> MorningFreeze:
    manifest = store.read_json(path)
    if manifest.get("version") != 1:
        raise ContractError("unsupported morning freeze version")
    frame = store.read_parquet(manifest["frame_path"])
    if canonical_frame_sha(frame) != manifest["frame_sha"]:
        raise ContractError("morning freeze frame hash mismatch")
    freeze = MorningFreeze(
        _date(manifest["day"]),
        aware_utc(manifest["cutoff_at"]),
        aware_utc(manifest["completed_at"]),
        manifest["mode"],
        frame,
        manifest["semantic_sha"],
        manifest["schema_sha"],
        manifest["audit"],
        aware_utc(manifest["started_at"]) if manifest.get("started_at") else None,
        manifest["eligible"],
        manifest.get("builder_sha", ""),
        manifest.get("source_observation_sha", ""),
    )
    validate_morning_freeze(freeze)
    return freeze
