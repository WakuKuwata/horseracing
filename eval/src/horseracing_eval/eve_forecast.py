"""File contract for one saved previous-day forecast per race."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

from .source_exclusive180 import digest, require

SCHEMA = "eve-forecast-v1"
JST = dt.timezone(dt.timedelta(hours=9))
RACE_ID = re.compile(r"[0-9]{12}")
HORSE_ID = re.compile(r"[0-9]{10}")


def preview_path(root: Path, day: dt.date, race_id: str) -> Path:
    require(RACE_ID.fullmatch(race_id), "EVE_RACE_ID_INVALID")
    return root / "artifacts/source-exclusive180/eve" / day.isoformat() / f"{race_id}.json"


def _instant(raw) -> dt.datetime:
    instant = dt.datetime.fromisoformat(raw)
    require(instant.utcoffset() is not None, "EVE_TIME_INVALID")
    return instant


def validate_preview(value, day: dt.date, race_id: str, *, now: dt.datetime) -> dict:
    require(
        value["schema_version"] == SCHEMA
        and value["race_id"] == race_id
        and value["race_date"] == day.isoformat()
        and value["forecast_sha"]
        == digest({k: v for k, v in value.items() if k != "forecast_sha"}),
        "EVE_PREVIEW_INVALID",
    )
    previous_day = day - dt.timedelta(days=1)
    computed = _instant(value["computed_at"])
    require(computed.astimezone(JST).date() == previous_day and computed <= now, "EVE_TIME_INVALID")
    official_market = value["market_used"] == "jra_official"
    require(
        value["market_used"] in {"jra_official", "jrdb_reference"}
        and isinstance(value["model_version"], str)
        and bool(value["model_version"]),
        "EVE_MODEL_INVALID",
    )
    if official_market:
        observed = _instant(value["odds_observed_at"])
        require(
            value["odds_kind"] in {"advance", "prev_day_final"}
            and observed.astimezone(JST).date() == previous_day
            and observed <= computed,
            "EVE_ODDS_INVALID",
        )
        if value["odds_official_at"] is not None:
            official = _instant(value["odds_official_at"])
            require(
                official.astimezone(JST).date() == previous_day and official <= observed,
                "EVE_ODDS_INVALID",
            )
    else:
        require(
            all(
                value[k] is None
                for k in ("odds_kind", "odds_observed_at", "odds_official_at", "odds_display_time")
            ),
            "EVE_ODDS_INVALID",
        )
    rows = value["horses"]
    require(isinstance(rows, list) and 2 <= len(rows) <= 18, "EVE_FIELD_INVALID")
    numbers, ids = set(), set()
    for row in rows:
        horse_id, number = row["horse_id"], row["horse_number"]
        chance, odds = row["win_probability"], row["win_odds"]
        require(
            type(number) is int
            and 1 <= number <= 18
            and number not in numbers
            and HORSE_ID.fullmatch(horse_id)
            and horse_id not in ids
            and isinstance(row["horse_name"], str)
            and bool(row["horse_name"].strip())
            and type(chance) in {int, float}
            and math.isfinite(chance)
            and 0 <= chance <= 1,
            "EVE_FIELD_INVALID",
        )
        require(
            (type(odds) in {int, float} and math.isfinite(odds) and odds >= 1)
            if official_market
            else odds is None,
            "EVE_ODDS_INVALID",
        )
        numbers.add(number)
        ids.add(horse_id)
    return value


def read_preview(path: Path, day: dt.date, race_id: str, *, now: dt.datetime) -> dict:
    require(not any(p.is_symlink() for p in (path, *path.parents)), "EVE_PREVIEW_PATH_INVALID")
    require(path.stat().st_size <= 96_000, "EVE_PREVIEW_INVALID")
    return validate_preview(json.loads(path.read_bytes()), day, race_id, now=now)
