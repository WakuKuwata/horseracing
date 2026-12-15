"""Closed going vocabulary shared by research projections and live official input.

No collection, model imports, fitted state, or permissive unknown-to-NA mapping.
Original receipts are never rewritten; callers retain the returned trace beside
their source evidence. Missing input remains missing for downstream eligibility.
"""

from __future__ import annotations

import hashlib
import json
from types import MappingProxyType

VERSION = "jrdb195-going-canonical-v1"
GOING_MAP = MappingProxyType(
    {"良": "良", "稍": "稍", "稍重": "稍", "重": "重", "不": "不", "不良": "不"}
)
DEFINITION = {
    "version": VERSION,
    "column": "going",
    "mapping": dict(GOING_MAP),
    "missing": "preserved; never inferred",
    "unknown_nonmissing": "reject; no stripping, fuzzy aliases or unknown category",
    "evidence": "preserve raw receipt and raw_value, canonical_value, transform_version",
    "existing_semantics": "horseracing_scrape.jrdb.normalize.going_norm six definite labels",
}
SCHEMA_SHA = hashlib.sha256(
    json.dumps(
        DEFINITION, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
).hexdigest()


class CanonicalInputNotReady(ValueError):
    """An unapproved token cannot become a usable model category."""


def normalize_going(value):
    """Map exactly six known strings; None is the JSON missing representation."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in GOING_MAP:
        raise CanonicalInputNotReady("JRDB195_UNKNOWN_GOING_TOKEN")
    return GOING_MAP[value]


def going_evidence(value):
    """Trace values are separate from, and never alter, the pinned raw receipt."""
    return {
        "raw_value": value,
        "canonical_value": normalize_going(value),
        "transform_version": VERSION,
    }


def project_frame(frame):
    """Copy a pandas frame, preserving every cell/type/order except known aliases.

    pandas is imported only for the offline DataFrame API; live scalar use has
    stdlib dependencies only. Missing scalar objects are preserved verbatim.
    """
    import pandas as pd

    if "going" not in frame:
        raise CanonicalInputNotReady("JRDB195_GOING_COLUMN_REQUIRED")
    result = frame.copy(deep=True)
    changes = []
    values = []
    for i, value in enumerate(frame.going):
        if (
            not isinstance(value, str)
            and pd.api.types.is_scalar(value)
            and pd.isna(value)
        ):
            canonical = value
        else:
            canonical = normalize_going(value)
        values.append(canonical)
        if isinstance(value, str) and canonical != value:
            changes.append(
                {
                    "row_position": i,
                    **going_evidence(value),
                }
            )
    # Explicit original dtype also rejects categorical vocabularies that cannot
    # represent the canonical output instead of silently converting it to NA.
    if isinstance(frame.going.dtype, pd.CategoricalDtype):
        required = {v for v in values if isinstance(v, str)}
        if not required <= set(frame.going.cat.categories):
            raise CanonicalInputNotReady("JRDB195_CANONICAL_CATEGORY_NOT_REPRESENTABLE")
    result["going"] = pd.Series(values, index=frame.index, dtype=frame.going.dtype)
    return result, pd.DataFrame(
        changes,
        columns=["row_position", "raw_value", "canonical_value", "transform_version"],
    )
