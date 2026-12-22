"""Selected, source-native fields for the offline JRDB candidate dataset."""

import datetime as dt
from decimal import Decimal

from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout import Field, kyi, sed, srb, tyb
from horseracing_scrape.jrdb.research179.layouts import research_layout


def fields(layout, names):
    by_name = {field.name: field for field in layout.fields}
    return tuple(by_name[name] for name in names.split())


def code(name, start, length):
    return Field(name, start, length, codec="code")


RESEARCH = {kind: research_layout(kind) for kind in ("CHA", "CYB", "SKB")}
LAYOUTS = {
    "KYI": kyi.LAYOUT,
    "SED": sed.LAYOUT,
    "SRB": srb.LAYOUT,
    "TYB": tyb.LAYOUT,
    **RESEARCH,
}
FIELDS = {
    "KYI": (
        *fields(
            kyi.LAYOUT,
            "kijun_odds kijun_place_odds weight weight_diff cancelled",
        ),
        code("hoof_code", 164, 2),
        code("blinker", 171, 1),
        code("prediction_marks", 327, 7),
        code("tenkai_mark", 395, 1),
        code("transport_code", 469, 1),
        code("running_form", 470, 8),
        code("body_type", 478, 24),
        code("body_type_evaluations", 502, 9),
        code("horse_special_mentions", 511, 9),
        code("manken_mark", 538, 1),
        code("gekiso_type", 540, 2),
        code("entry_date", 562, 8),
        code("facility_name", 573, 50),
        code("facility_rank", 623, 1),
        code("stable_rank", 624, 1),
    ),
    "SED": (
        *fields(
            sed.LAYOUT,
            "odds10_win odds10_place final_place_odds_low final_win_odds "
            "finish_order abnormal_code post_time first_3f_lead_diff last_3f_lead_diff",
        ),
        Field("track_adjustment", 189, 3, "Z"),
        Field("front_trouble", 204, 3, "Z"),
        Field("middle_trouble", 207, 3, "Z"),
        Field("back_trouble", 210, 3, "Z"),
        code("race_pace_flow", 366, 2),
        code("horse_pace_flow", 368, 2),
    ),
    "SRB": (
        *tuple(
            field
            for field in srb.LAYOUT.fields
            if field.name.startswith(("lap_", "bias_"))
        ),
        *fields(srb.LAYOUT, "pace_up_position race_comment"),
    ),
    "TYB": (
        *fields(
            tyb.LAYOUT,
            "paddock_index gear_change leg_condition cancelled odds_index sogo_index "
            "tyb_win_odds_snapshot tyb_place_odds_snapshot weight weight_diff "
            "odds_mark paddock_mark sogo_mark batai_code kehai_code post_time",
        ),
        Field("odds_taken_at", 85, 4, codec="hhmm"),
    ),
    "SKB": (
        *RESEARCH["SKB"].fields[4:],
        *(
            Field(name, start, 40)
            for name, start in (
                ("paddock_comment", 114),
                ("leg_comment", 154),
                ("gear_comment", 194),
                ("race_comment", 234),
            )
        ),
    ),
    "CHA": RESEARCH["CHA"].fields[2:],
    "CYB": RESEARCH["CYB"].fields[2:],
}
PRE_RACE = {"KYI", "CHA", "CYB"}
POST_RACE = {"SED", "SRB", "SKB"}
POSITIONAL_CODES = {
    "prediction_marks",
    "running_form",
    "body_type",
    "body_type_evaluations",
    "horse_special_mentions",
    "bias_corner_1",
    "bias_corner_2",
    "bias_backstretch",
    "bias_corner_3",
    "bias_corner_4",
    "bias_straight",
}


def sql_type(field):
    if field.codec in {"code", "yyyymmdd", "hhmm"}:
        return "TEXT"
    if field.type in {"9", "Z"} or field.codec in {"flag", "signed"}:
        return "REAL" if "." in field.fmt or field.scale != 1 else "INTEGER"
    return "TEXT"


def sqlite_value(value):
    if isinstance(value, (dt.time, dt.date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def decode_member(kind, day, raw):
    """Verify row identity and preserve the difference between a blank and a zero."""
    records, frame_errors, _ = split_records(raw, LAYOUTS[kind].record_length - 2)
    rows = []
    field_errors = {}
    rejected = len(frame_errors)
    outside_jra = 0
    keys = set()
    encoded_day = day.strftime("%Y%m%d").encode()
    for line, _, data in records:
        try:
            race_id = race_id_from_key(data[:8].decode("ascii"), file_year=day.year)
            if race_id is None:
                outside_jra += 1
                continue
            if race_id[:4] != str(day.year):
                raise ValueError("row race year differs")
            horse_number = 0 if kind == "SRB" else int(data[8:10])
            if kind != "SRB" and not 1 <= horse_number <= 18:
                raise ValueError("horse number out of range")
            if kind in {"SED", "SKB"} and data[18:26] != encoded_day:
                raise ValueError("row race date differs")
            horse_id = None
            if kind in {"KYI", "SED", "SKB"}:
                horse_id = horse_id_from_blood_no(
                    data[10:18].decode("ascii"), race_year=day.year
                )
        except (JrdbDecodeError, ValueError):
            rejected += 1
            continue
        key = (race_id, horse_number)
        if key in keys:
            raise ValueError("CANDIDATE_DUPLICATE_RACE_HORSE")
        keys.add(key)
        values = []
        for f in FIELDS[kind]:
            try:
                if f.name in POSITIONAL_CODES:
                    raw_code = data[f.slice].decode("ascii")
                    values.append(raw_code if raw_code.strip() else None)
                else:
                    values.append(sqlite_value(decode_field(data, f, line)))
            except (JrdbDecodeError, UnicodeError):
                field_errors[f.name] = field_errors.get(f.name, 0) + 1
                values.append(None)
        rows.append((race_id, horse_number, horse_id, line, *values))
    return rows, rejected, outside_jra, field_errors
