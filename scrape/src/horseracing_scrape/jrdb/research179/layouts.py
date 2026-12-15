"""Research allowlists transcribed from the public JRDB fixed-length specifications.

Positions include the race key and are 1-based; record lengths include CRLF. No layout here
is added to the production registry or changes a production skip field.
"""

import hashlib
import json
from dataclasses import dataclass

from ..layout import Field


@dataclass(frozen=True)
class ResearchLayout:
    kind: str
    version: str
    record_length: int
    fields: tuple[Field, ...]
    source: str


def _f(name, start, length, typ="X", codec=None):
    return Field(name, start, length, typ, codec=codec)


KEYS = (_f("race_key", 1, 8), _f("horse_number", 9, 2, "9"))
LAYOUTS = {
    "KYI": ResearchLayout(
        "KYI",
        "11a",
        1024,
        KEYS
        + (
            _f("blood_reg_no", 11, 8),
            _f("blinker_code", 171, 1),
            _f("transport_code", 469, 1),
            _f("rest_reason", 542, 2),
            _f("starts_since_entry", 560, 2, "Z"),
            _f("entry_date", 562, 8, codec="yyyymmdd"),
            _f("provided_stable_days", 570, 3, "Z"),
            _f("facility_name", 573, 50),
        ),
        "https://jrdb.com/program/Kyi/kyi_doc.txt",
    ),
    "CYB": ResearchLayout(
        "CYB",
        "2e",
        96,
        KEYS
        + (
            _f("training_type", 11, 2),
            _f("course_type", 13, 1),
            *tuple(
                _f("course_" + name, 14 + i * 2, 2)
                for i, name in enumerate(("slope", "wood", "dirt", "turf", "pool", "jump", "poly"))
            ),
            _f("distance_type", 28, 1),
            _f("focus_type", 29, 1),
            _f("workout_index", 30, 3, "Z"),
            _f("finish_index", 33, 3, "Z"),
            _f("quantity_grade", 36, 1),
            _f("finish_change_code", 37, 1),
            _f("week_before_index", 87, 3, "Z"),
            _f("week_before_course", 90, 2),
        ),
        "https://jrdb.com/program/Cyb/cyb_doc.txt",
    ),
    "CHA": ResearchLayout(
        "CHA",
        "1c",
        64,
        KEYS
        + (
            _f("weekday", 11, 2),
            _f("workout_date", 13, 8, codec="yyyymmdd"),
            _f("reps", 21, 1, "9"),
            _f("course", 22, 2),
            _f("work_kind", 24, 1),
            _f("work_state", 25, 2),
            _f("rider", 27, 1),
            _f("furlongs", 28, 1, "9"),
            _f("ten_raw", 29, 3, "Z"),
            _f("middle_raw", 32, 3, "Z"),
            _f("last_raw", 35, 3, "Z"),
            _f("ten_index", 38, 3, "Z"),
            _f("middle_index", 41, 3, "Z"),
            _f("last_index", 44, 3, "Z"),
            _f("workout_index", 47, 3, "Z"),
            _f("paired_result", 50, 1),
            _f("paired_kind", 51, 1),
            _f("paired_age", 52, 2, "Z"),
            _f("paired_class", 54, 2),
        ),
        "https://jrdb.com/program/Cha/cha_doc.txt",
    ),
    "SKB": ResearchLayout(
        "SKB",
        "3a",
        304,
        KEYS
        + (
            _f("blood_reg_no", 11, 8),
            _f("race_date", 19, 8, codec="yyyymmdd"),
            *tuple(_f(f"special_code_{i + 1}", 27 + i * 3, 3) for i in range(6)),
            *tuple(_f(f"gear_code_{i + 1}", 45 + i * 3, 3) for i in range(8)),
            *tuple(
                _f(name, 274 + i * 3, 3)
                for i, name in enumerate(
                    (
                        "bit_code",
                        "bandage_code",
                        "shoe_code",
                        "hoof_code",
                        "shin_code",
                        "splint_code",
                    )
                )
            ),
        ),
        "https://jrdb.com/program/Skb/skb_doc.txt",
    ),
}


def research_layout(kind: str, version: str | None = None) -> ResearchLayout:
    lay = LAYOUTS.get(kind.upper())
    if lay is None or (version is not None and version != lay.version):
        raise ValueError("unknown research layout/version")
    return lay


def research_layout_sha(kind: str) -> str:
    lay = research_layout(kind)
    payload = {
        "kind": lay.kind,
        "version": lay.version,
        "length": lay.record_length,
        "fields": [(f.name, f.start, f.length, f.type, f.codec) for f in lay.fields],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
