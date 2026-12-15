"""Pure allowlisted decoding; raw existence is never semantic or as-of proof."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass

from ..decode import decode_field, split_records
from ..errors import JrdbDecodeError
from ..ids import race_id_from_key
from .layouts import research_layout

ENUMS = {
    "blinker_code": {"1", "2", "3"},
    "work_kind": {"1", "2", "3"},
    "paired_kind": {"1", "2", "3"},
    "rider": {"1", "2", "3", "4", "5"},
    "paired_result": {"1", "2", "3"},
    "weekday": {"月", "火", "水", "木", "金", "土", "日"},
    "distance_type": set("01234"),
    "focus_type": set("01234"),
    "quantity_grade": set("ABCD"),
    "finish_change_code": set("12345"),
}
UNVERIFIED_CLOCKS = {"ten_raw", "middle_raw", "last_raw"}
UNVERIFIED_CODES = {
    "transport_code",
    "rest_reason",
    "training_type",
    "course_type",
    "course",
    "work_state",
    "week_before_course",
    "paired_class",
}


@dataclass(frozen=True)
class DecodedResearchFile:
    kind: str
    version: str
    rows: tuple[dict, ...]
    rejected_rows: tuple[dict, ...]
    framing: str
    layout_sha: str

    def to_dict(self):
        return {
            "kind": self.kind,
            "version": self.version,
            "rows": list(self.rows),
            "rejected_rows": list(self.rejected_rows),
            "framing": self.framing,
            "layout_sha": self.layout_sha,
        }


def decode_research_bytes(raw: bytes, kind: str, *, version=None, data_date=None, codebooks=None):
    lay = research_layout(kind, version)
    if isinstance(data_date, str):
        data_date = dt.date.fromisoformat(data_date)
    layout_sha = hashlib.sha256(
        json.dumps(
            {
                "kind": lay.kind,
                "version": lay.version,
                "length": lay.record_length,
                "fields": [(f.name, f.start, f.length, f.type, f.codec) for f in lay.fields],
                "semantic_schema": "179-v1",
                "codebooks": {name: sorted(codes) for name, codes in (codebooks or {}).items()},
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    framed, bad, framing = split_records(raw, lay.record_length - 2)
    member_sha256 = hashlib.sha256(raw).hexdigest()
    rejected = [
        {"line_no": x.line_no, "record_number": x.record_no, "reason": x.reason} for x in bad
    ]
    rows = []
    for line, record, data in framed:
        values, codes, missing, units, permissions, errors = {}, {}, {}, {}, {}, []
        for field in lay.fields:
            try:
                codes[field.name] = data[field.slice].decode("cp932").strip(" 　") or None
                value = decode_field(data, field, line)
                reason = "UNKNOWN" if value is None else None
                allowed = ENUMS.get(field.name)
                if codebooks and field.name in codebooks:
                    allowed = set(codebooks[field.name])
                if allowed is not None and value is not None and value not in allowed:
                    value, reason = None, "INVALID"
                elif field.name in UNVERIFIED_CODES and value is not None and allowed is None:
                    value, reason = None, "UNKNOWN"
                if field.name.startswith("course_") and field.name in {
                    "course_slope",
                    "course_wood",
                    "course_dirt",
                    "course_turf",
                    "course_pool",
                    "course_jump",
                    "course_poly",
                }:
                    if value in ("00", "01"):
                        value = int(value)
                    elif value is not None:
                        value, reason = None, "INVALID"
                if field.name == "horse_number" and (value is None or not 1 <= value <= 18):
                    raise ValueError("horse_number_invalid")
                values[field.name] = value
                if reason:
                    missing[field.name] = reason
                units[field.name] = (
                    "UNVERIFIED" if field.name in UNVERIFIED_CLOCKS else "NOT_APPLICABLE"
                )
                permissions[field.name] = (
                    "UNVERIFIED"
                    if field.name in UNVERIFIED_CLOCKS
                    or lay.kind == "SKB"
                    or (field.name in UNVERIFIED_CODES and allowed is None)
                    else "HISTORICAL_ONLY"
                    if "index" in field.name
                    else "ALLOWED"
                )
            except (JrdbDecodeError, UnicodeDecodeError, ValueError):
                values[field.name] = None
                missing[field.name] = "INVALID"
                permissions[field.name] = "UNVERIFIED"
                units[field.name] = "UNVERIFIED"
                errors.append(field.name)
        try:
            rid = race_id_from_key(
                values.get("race_key") or "", file_year=data_date.year if data_date else None
            )
            if rid is None or values.get("horse_number") is None:
                raise ValueError
        except (JrdbDecodeError, ValueError):
            rejected.append({"line_no": line, "record_number": record, "reason": "invalid_key"})
            continue
        from .receipts import make_decoded_row_id

        rows.append(
            {
                "race_id": rid,
                "horse_number": values["horse_number"],
                "race_date": data_date.isoformat() if data_date else None,
                "record_number": record,
                "kind": lay.kind,
                "layout_sha": layout_sha,
                "decoded_row_id": make_decoded_row_id(member_sha256, record, layout_sha),
                "raw_field_codes": codes,
                "validated_values": values,
                "field_missing_reasons": missing,
                "unit_status": units,
                "field_permissions": permissions,
                "validation_errors": errors,
            }
        )
    if not rows:
        raise ValueError("no valid research rows")
    return DecodedResearchFile(
        lay.kind, lay.version, tuple(rows), tuple(rejected), framing.terminator, layout_sha
    )
