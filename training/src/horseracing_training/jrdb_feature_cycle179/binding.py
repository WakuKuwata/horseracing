"""Canonical-key binding and conservative field semantics, independent of scrape imports."""

from __future__ import annotations

import datetime as dt
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .availability import is_missing
from .records import ContractError

ALIASES = {
    "blinker": "blinker_code",
    "transport_kubun": "transport_code",
    "rest_reason_code": "rest_reason",
    "nyukyu_nth": "starts_since_entry",
    "nyukyu_date": "entry_date",
    "nyukyu_days_before": "provided_stable_days",
    "hoboku_saki": "facility_name",
    "chokyo_type": "training_type",
    "chokyo_distance": "distance_type",
    "chokyo_focus": "focus_type",
    "one_week_index": "week_before_index",
    "course_hanro": "course_slope",
}
COURSE_FLAGS = tuple(
    f"course_{x}" for x in ("slope", "wood", "dirt", "turf", "pool", "jump", "poly")
)
KNOWN_CODES = {
    "blinker_code": {"1", "2", "3"},
    "work_kind": {"1", "2", "3"},
    "paired_kind": {"1", "2", "3"},
    "paired_result": {"1", "2", "3"},
    "rider": {"1", "2", "3", "4", "5"},
    "quantity_grade": {"A", "B", "C", "D"},
    "distance_type": {"0", "1", "2", "3", "4"},
    "focus_type": {"0", "1", "2", "3", "4"},
}
NUMERIC_RANGES = {
    "reps": (1, 9),
    "furlongs": (1, 9),
    "paired_age": (2, 30),
    "starts_since_entry": (1, 99),
    "provided_stable_days": (0, 999),
}
NUMERIC_NAMES = frozenset(NUMERIC_RANGES) | {
    "workout_index",
    "finish_index",
    "week_before_index",
    "ten_raw",
    "middle_raw",
    "last_raw",
}
DATE_FIELDS = {"workout_date", "entry_date"}


def _number(value: Any) -> float:
    if is_missing(value) or isinstance(value, bool):
        return np.nan
    if isinstance(value, str) and not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value.strip()):
        return np.nan
    try:
        result = float(value)
    except (ValueError, TypeError):
        return np.nan
    return result if math.isfinite(result) else np.nan


def semantic_validate(
    kind: str, values: Mapping[str, Any], *, codebooks: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Keep invalid/unknown fields missing without changing original raw field codes."""
    if kind.upper() not in {"KYI", "CHA", "CYB", "SKB"}:
        raise ContractError("unsupported research observation kind")
    codebooks = codebooks or {}
    output, reasons = {}, {}
    for raw_name, raw_value in values.items():
        name = ALIASES.get(raw_name, raw_name)
        if is_missing(raw_value):
            output[name], reasons[name] = np.nan, "UNKNOWN"
            continue
        if name in COURSE_FLAGS:
            text = str(raw_value).strip()
            if text in {"00", "01"}:
                output[name] = float(int(text))
            elif (
                not isinstance(raw_value, bool)
                and isinstance(raw_value, (int, float))
                and raw_value in (0, 1)
            ):
                output[name] = float(raw_value)
            else:
                output[name], reasons[name] = np.nan, "INVALID"
        elif name in NUMERIC_NAMES:
            value = _number(raw_value)
            if not math.isnan(value) and value != int(value):
                value = np.nan
            bounds = NUMERIC_RANGES.get(name)
            if bounds and (
                math.isnan(value) or not bounds[0] <= value <= bounds[1] or value != int(value)
            ):
                value = np.nan
            output[name] = value
            if math.isnan(value):
                reasons[name] = "INVALID"
        elif name in DATE_FIELDS:
            try:
                text = str(raw_value).strip()
                parsed = (
                    dt.datetime.strptime(text, "%Y%m%d").date()
                    if re.fullmatch(r"\d{8}", text)
                    else dt.date.fromisoformat(text[:10])
                )
                output[name] = parsed.isoformat()
            except (TypeError, ValueError):
                output[name], reasons[name] = np.nan, "INVALID"
        else:
            text = str(raw_value).strip()
            allowed = codebooks.get(name, KNOWN_CODES.get(name))
            if allowed is not None and text not in {str(x) for x in allowed}:
                output[name], reasons[name] = np.nan, "INVALID"
            elif len(text) > (100 if name == "facility_name" else 64):
                output[name], reasons[name] = np.nan, "INVALID"
            else:
                output[name] = text
    return output, reasons


@dataclass(frozen=True)
class BindingResult:
    frame: pd.DataFrame
    observations: pd.DataFrame
    audit: dict[str, Any]


def _key(row: Mapping[str, Any]) -> tuple[str, int] | None:
    race_id = row.get("race_id")
    number = _number(row.get("horse_number"))
    if not isinstance(race_id, str) or re.fullmatch(r"[0-9]{12}", race_id) is None:
        return None
    if not np.isfinite(number) or number != int(number) or not 1 <= number <= 99:
        return None
    return race_id, int(number)


def bind_observations(
    base_rows: pd.DataFrame, observations: pd.DataFrame, selected_kyi: pd.DataFrame
) -> BindingResult:
    """KYI-proven canonical identity only; the base field always remains a left join."""
    base = base_rows.copy()
    required = {"race_id", "horse_id", "horse_number"}
    if not required.issubset(base) or not required.issubset(selected_kyi):
        raise ContractError("base and KYI require race/horse/number keys")
    if (
        base.duplicated(["race_id", "horse_number"]).any()
        or base.duplicated(["race_id", "horse_id"]).any()
    ):
        raise ContractError("base field keys must be unique")
    base_records = base.to_dict("records")
    if any(_key(x) is None for x in base_records):
        raise ContractError("canonical 12-digit race and integer horse-number keys required")
    base_by_key = {_key(x): x for x in base_records}
    kyi_by_key: dict[tuple, list] = {}
    for row in selected_kyi.to_dict("records"):
        key = _key(row)
        if key is None:
            continue
        kyi_by_key.setdefault(key, []).append(row)
    result, counts = [], Counter(total=len(observations), bound=0)
    for observation in observations.to_dict("records"):
        key = _key(observation)
        if key is None:
            counts["missing_keys"] += 1
            continue
        target = base_by_key.get(key)
        if target is None:
            counts["outside_base_field"] += 1
            continue
        candidates = kyi_by_key.get(key, [])
        wanted = observation.get(
            "selected_kyi_member_sha", observation.get("selected_kyi_blob_sha")
        )
        if not is_missing(wanted):
            candidates = [
                x
                for x in candidates
                if str(x.get("member_sha256", x.get("member_sha", ""))) == str(wanted)
            ]
        signatures = {
            (str(x.get("horse_id")), str(x.get("member_sha256", x.get("member_sha", ""))))
            for x in candidates
        }
        if len(signatures) != 1 or len(candidates) != 1:
            counts["ambiguous_kyi" if candidates else "missing_kyi"] += 1
            continue
        chosen = candidates[0]
        canonical = chosen.get("horse_id")
        if is_missing(canonical) or str(canonical) != str(target["horse_id"]):
            counts["horse_id_mismatch"] += 1
            continue
        supplied = observation.get("horse_id")
        if not is_missing(supplied) and str(supplied) != str(canonical):
            counts["horse_id_mismatch"] += 1
            continue
        row = dict(observation)
        row["horse_id"] = str(canonical)
        row["selected_kyi_member_sha"] = chosen.get("member_sha256", chosen.get("member_sha"))
        if "race_date" not in row and "race_date" in target:
            row["race_date"] = target["race_date"]
        raw = row.get("validated_values", row.get("values", {}))
        raw = raw if isinstance(raw, Mapping) else {}
        row["validated_values"], row["semantic_missing_reasons"] = semantic_validate(
            str(row.get("kind", "")), raw
        )
        row["validated_values"] = {
            name: None if is_missing(value) else value
            for name, value in row["validated_values"].items()
        }
        result.append(row)
        counts["bound"] += 1
    bound = pd.DataFrame(
        result,
        columns=list(
            dict.fromkeys(
                [
                    *observations.columns,
                    "horse_id",
                    "race_date",
                    "selected_kyi_member_sha",
                    "validated_values",
                    "semantic_missing_reasons",
                ]
            )
        ),
    )
    n = Counter((str(x["race_id"]), str(x["horse_id"])) for x in result)
    base["observation_count"] = [
        n[(str(x["race_id"]), str(x["horse_id"]))] for x in base.to_dict("records")
    ]
    counts["base_rows"] = len(base)
    counts["missing_horses"] = int((base.observation_count == 0).sum())
    return BindingResult(base, bound, dict(counts))
