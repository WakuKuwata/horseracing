"""Serve saved previous-day previews through the read-only race API."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from horseracing_eval.eve_forecast import RACE_ID, preview_path, read_preview
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..deps import get_session
from ..queries import get_race
from ..source_exclusive180 import ROOT

router = APIRouter(tags=["eve-forecast"])


class EveForecastHorse(BaseModel):
    horse_id: str
    horse_number: int
    horse_name: str
    win_probability: float
    win_odds: float | None


class EveForecast(BaseModel):
    status: Literal["ready", "unavailable"]
    race_id: str
    race_date: dt.date
    computed_at: dt.datetime | None = None
    odds_observed_at: dt.datetime | None = None
    odds_official_at: dt.datetime | None = None
    odds_display_time: str | None = None
    odds_kind: Literal["advance", "prev_day_final"] | None = None
    market_used: Literal["jra_official", "jrdb_reference"] | None = None
    model_version: str | None = None
    horses: list[EveForecastHorse] = Field(default_factory=list)
    reason: str | None = None


@router.get("/races/{race_id}/eve-forecast", response_model=EveForecast)
def eve_forecast(race_id: str, session: Session = Depends(get_session)):
    if not RACE_ID.fullmatch(race_id):
        raise HTTPException(status_code=422, detail="invalid race_id")
    race = get_race(session, race_id)
    if race is None:
        raise HTTPException(status_code=404, detail="race not found")
    day = race.race_date
    try:
        data = read_preview(
            preview_path(ROOT, day, race_id), day, race_id, now=dt.datetime.now(dt.UTC)
        )
        return EveForecast(status="ready", **data)
    except FileNotFoundError:
        reason = "not_saved"
    except (OSError, KeyError, TypeError, ValueError):
        reason = "invalid_snapshot"
    return EveForecast(status="unavailable", race_id=race_id, race_date=day, reason=reason)
