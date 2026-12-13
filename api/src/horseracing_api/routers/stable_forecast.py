"""Read the saved JRDB-only forecast for the current starter field."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from horseracing_eval import stable_forecast as saved
from horseracing_eval.source_exclusive180 import CONTRACT_SHA, VERSION, digest, require
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..deps import get_session
from ..queries import get_race
from ..source_exclusive180 import ROOT, current_entry_keys
from ..stable_forecast_odds import latest_quote

router = APIRouter(tags=["stable-forecast"])


class StableForecastHorse(BaseModel):
    horse_id: str
    horse_number: int
    win_probability: float
    top2_probability: float
    top3_probability: float
    place_probability: float | None
    win_expected_return: float | None = None
    place_expected_return_low: float | None = None
    place_expected_return_high: float | None = None


class StableForecast(BaseModel):
    status: Literal["ready", "unavailable"]
    race_id: str
    race_date: dt.date
    model_version: str | None = None
    input_as_of: dt.datetime | None = None
    computed_at: dt.datetime | None = None
    place_depth: Literal[2, 3] | None = None
    odds_official_at: dt.datetime | None = None
    odds_observed_at: dt.datetime | None = None
    reason: Literal["not_saved", "field_changed", "invalid_snapshot"] | None = None
    horses: list[StableForecastHorse] = Field(default_factory=list)


def race_track_type(race, race_id):
    """Read race type from the registered JRDB card when its full receipt verifies."""
    fallback = getattr(race, "track_type", None)
    day = race.race_date.isoformat()
    config = Path(os.environ.get("HORSERACING_SOURCE180_MODEL_CONFIG", ROOT / "config/source-exclusive-model180.json"))
    try:
        require(not any(p.is_symlink() for p in (config, *config.parents)), "STABLE_ENTRY_CONFIG_PATH_INVALID")
        activation = json.loads(config.read_bytes())
        ref = activation.get("entry_receipts", {}).get(day)
        if ref is None:
            return fallback
        require(
            activation["status"] == "ACTIVE"
            and activation["source_contract_version"] == VERSION
            and activation["source_contract_sha"] == CONTRACT_SHA
            and activation["activation_sha"] == digest({k: v for k, v in activation.items() if k != "activation_sha"}),
            "STABLE_ENTRY_CONFIG_INVALID",
        )
        path = Path(ref["path"])
        receipt_roots = (ROOT / "artifacts/source-exclusive180", ROOT / "artifacts/jrdb-morning184/runs")
        require(path.is_absolute() and ".." not in path.parts
                and any(path.is_relative_to(parent) for parent in receipt_roots)
                and not any(p.is_symlink() for p in (path, *path.parents)), "STABLE_ENTRY_RECEIPT_PATH_INVALID")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == ref["file_sha"], "STABLE_ENTRY_RECEIPT_BYTES_CHANGED")
        value = json.loads(raw)
        require(
            value["day"] == day and value["status"] == "COMMITTED" and value["decode_profile"] == "jrdb_canonical"
            and value["source_contract_version"] == VERSION and value["source_contract_sha"] == CONTRACT_SHA
            and value["legacy_mapping_dependency"] is False and digest(value) == ref["semantic_sha"],
            "STABLE_ENTRY_RECEIPT_INVALID",
        )
        tracks = {row["track_type"] for row in value["native_rows"] if row["race_id"] == race_id}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return fallback
    if len(tracks) == 1:
        track = tracks.pop()
        if track in ("芝", "ダ", "ダート", "障", "障害"):
            return track
    return fallback


def _verify_inputs(path, value):
    proof = path.parent / "inputs" / f"{value['input_sha']}.json"
    require(not any(p.is_symlink() for p in (proof, *proof.parents))
            and proof.stat().st_size <= 128_000, "STABLE_INPUT_PROOF_INVALID")
    raw = json.loads(proof.read_bytes())
    require(
        digest({k: v for k, v in raw.items() if k != "input_sha"})
        == raw["input_sha"] == value["input_sha"]
        and raw["release_sha"] == value["release_sha"]
        and raw["as_of"] == value["input_as_of"]
        and raw["target_market_prices_used"] is False
        and saved.SHA.fullmatch(raw["previous_runs_sha"]),
        "STABLE_INPUT_PROOF_INVALID",
    )
    if value["model_version"] in saved.OBSTACLE_MODELS:
        require(
            type(raw.get("track_code")) is int and raw["track_code"] == saved.OBSTACLE_TRACK_CODE,
            "STABLE_OBSTACLE_INPUT_TRACK_INVALID",
        )


def load_verified_forecast(race, race_id, *, now, obstacle):
    """The saved forecast this race's active release names, fully verified, or why there is none.

    Returns ``(value, None)`` or ``(None, "not_saved" | "invalid_snapshot")``. Shared with the
    eight-o'clock view so both read exactly the same forecast under the same checks."""
    day = race.race_date
    model_version = saved.MODEL
    active_sha = None
    try:
        if obstacle:
            active = saved.obstacle_release_for(ROOT, day, now=now)
            if active is None:
                return None, "not_saved"
        else:
            active = saved.release_for(ROOT, day, now=now, post=race.post_time)
        if active is not None:
            model_version = active["model_version"]
            active_sha = active["release_sha"]
        path = saved.forecast_path(ROOT, day, race_id, model=model_version)
        value = saved.read_forecast(path, day, race_id, now=now)
    except FileNotFoundError:
        return None, "not_saved"
    except (OSError, KeyError, TypeError, ValueError):
        return None, "invalid_snapshot"
    try:
        _verify_inputs(path, value)
        require(value["model_version"] == model_version
                and (active_sha is None or value["release_sha"] == active_sha),
                "STABLE_RELEASE_BINDING_INVALID")
        require(race.post_time is None or dt.datetime.fromisoformat(value["computed_at"]) < race.post_time,
                "STABLE_POST_TIME_CHANGED")
    except (OSError, KeyError, TypeError, ValueError):
        return None, "invalid_snapshot"
    return value, None


@router.get("/races/{race_id}/stable-forecast", response_model=StableForecast)
def stable_forecast(race_id: str, session: Session = Depends(get_session)):
    if not saved.RACE_ID.fullmatch(race_id):
        raise HTTPException(status_code=422, detail="invalid race_id")
    race = get_race(session, race_id)
    if race is None:
        raise HTTPException(status_code=404, detail="race not found")
    day = race.race_date
    now = dt.datetime.now(dt.UTC)
    value, reason = load_verified_forecast(
        race, race_id, now=now, obstacle=saved.is_obstacle(race_track_type(race, race_id)),
    )
    if value is not None:
        field = {(r["horse_id"], r["horse_number"]) for r in value["horses"]}
        if field == current_entry_keys(session, race_id):
            depth = value["place_depth"]
            quote = latest_quote(ROOT, race, field, now=now)
            horses = []
            for row in value["horses"]:
                place = row[saved.PROBABILITIES[depth - 1]] if depth is not None else None
                horse = {**row, "place_probability": place}
                if quote is not None:
                    prices = quote.prices[row["horse_id"], row["horse_number"]]
                    if prices.win is not None:
                        horse["win_expected_return"] = row["win_probability"] * prices.win
                    if place is not None and prices.place_low is not None:
                        horse["place_expected_return_low"] = place * prices.place_low
                        horse["place_expected_return_high"] = place * prices.place_high
                horses.append(horse)
            return StableForecast(
                status="ready", race_id=race_id, race_date=day,
                model_version=value["model_version"],
                input_as_of=value["input_as_of"], computed_at=value["computed_at"],
                place_depth=depth,
                odds_official_at=quote.official_at if quote is not None else None,
                odds_observed_at=quote.observed_at if quote is not None else None,
                horses=horses,
            )
        reason = "field_changed"
    return StableForecast(status="unavailable", race_id=race_id, race_date=day, reason=reason)
