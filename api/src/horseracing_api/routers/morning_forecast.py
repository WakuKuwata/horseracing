"""The eight-o'clock view: the saved JRDB-only forecast priced at the saved 08:00 JRA quote.

Spec 208. Display only and read-only: it fetches nothing, computes no prediction, writes nothing,
and is never a judgment record. It reads exactly two saved inputs every time:

- the flat race's stable forecast, chosen and verified exactly as ``/stable-forecast`` does
  (``load_verified_forecast``), and
- the 08:00 official single/place snapshot (``morning8_odds.read_snapshot``). No other quote (10
  o'clock, time slots) ever stands in for it, so "8時" is always the 08:00 capture.

It is shown only when the forecast, the current started field and the 08:00 quote name exactly the
same (horse_id, horse_number) set and every started horse has a win price. No horse is dropped and
no probability is renormalised. The response shape follows the slot view
(``purchase_candidates._market_view``) with its own ``logic_version`` prefix
``jrdb-stable-morning8-v1;`` so it can never pass for a sealed slot record
(``jrdb-stable-slot-v1;``). Its values never reach win-rank candidates, purchases, attention
conditions, prospective tallies or backtests: none of those read this endpoint.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from horseracing_eval import market_mix
from horseracing_eval import stable_forecast as saved
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .. import queries
from ..deps import get_session
from ..market_ev import MARKET_EV_THRESHOLD
from ..morning8_odds import read_snapshot
from ..source_exclusive180 import ExclusiveSourceInfo, SourceMarketEvAvailable, current_entry_keys
from .stable_forecast import load_verified_forecast, race_track_type

router = APIRouter(tags=["market-ev"])

LOGIC_VERSION = "jrdb-stable-morning8-v1;morning8;oddsobs=quote"

MorningReason = Literal[
    "not_flat", "post_passed", "forecast_unavailable", "forecast_invalid", "snapshot_unavailable",
    "win_odds_incomplete", "field_changed", "forecast_after_odds",
]


class MorningForecastAvailable(SourceMarketEvAvailable):
    """``computed_at`` is the saved forecast's own computation time (never the request time)."""

    odds_official_at: dt.datetime


class MorningForecastUnavailable(BaseModel):
    model_config = {"extra": "forbid"}

    status: Literal["unavailable"]
    race_id: str
    reason: MorningReason
    threshold: float = MARKET_EV_THRESHOLD


MorningForecastResponse = Annotated[
    MorningForecastAvailable | MorningForecastUnavailable, Field(discriminator="status")
]


def _empty(race_id, reason):
    return MorningForecastUnavailable(status="unavailable", race_id=race_id, reason=reason)


def read_morning_forecast(race, current, has_results, *, now, obstacle):
    """``current`` is the set of (horse_id, horse_number) of the race's started horses now."""
    rid = race.race_id
    if obstacle:
        return _empty(rid, "not_flat")
    if has_results or (race.post_time is not None and now >= race.post_time):
        return _empty(rid, "post_passed")
    value, problem = load_verified_forecast(race, rid, now=now, obstacle=False)
    if value is None:
        return _empty(rid, "forecast_unavailable" if problem == "not_saved" else "forecast_invalid")
    snapshot = read_snapshot(race, now=now)
    if snapshot.status not in ("available", "partial"):
        return _empty(rid, "snapshot_unavailable")
    quoted = {
        (row.horse_id, row.horse_number): row
        for row in snapshot.rows if row.entry_status == "started"
    }
    forecast = {(row["horse_id"], row["horse_number"]): row for row in value["horses"]}
    if not (forecast.keys() == current == quoted.keys()) or len(forecast) != len(value["horses"]):
        return _empty(rid, "field_changed")
    if any(row.win_odds is None for row in quoted.values()):
        return _empty(rid, "win_odds_incomplete")
    computed = dt.datetime.fromisoformat(value["computed_at"])
    if computed > snapshot.observed_at:
        return _empty(rid, "forecast_after_odds")
    version = value["model_version"]
    horses = []
    for key in sorted(forecast, key=lambda k: (k[1], k[0])):
        row, odds = forecast[key], quoted[key].win_odds
        # Same arithmetic as a sealed slot record (stable_slots.build): 0.2 × 6.0 is not above 1.2.
        expected = float(Decimal(str(row["win_probability"])) * Decimal(str(odds)))
        horses.append({
            "horse_id": key[0], "horse_number": key[1],
            "expected_return": expected, "odds_used": odds,
            "exceeds_threshold": expected > MARKET_EV_THRESHOLD,
            "expected_return_mix": None, "exceeds_mix_threshold": None,
            "top2_prob": row["top2_probability"], "top3_prob": row["top3_probability"],
        })
    return MorningForecastAvailable(
        status="available", race_id=rid, model_version=version, logic_version=LOGIC_VERSION,
        computed_at=computed, odds_observed_at=snapshot.observed_at,
        odds_official_at=snapshot.official_at,
        # The view is always priced at 08:00; whether today's odds moved since is not its question.
        odds_changed_after_compute=False, result_pending_at_compute=True,
        threshold=MARKET_EV_THRESHOLD, is_pseudo=True,
        mix={
            "status": "unavailable", "reason": "disabled",
            "threshold": market_mix.MIX_EV_THRESHOLD,
        },
        independent_heads={"status": "available", "model_version": version, "reason": None},
        horses=horses,
        source=ExclusiveSourceInfo(status="exclusive", effective_model_version=version),
    )


@router.get("/races/{race_id}/morning-forecast", response_model=MorningForecastResponse)
def morning_forecast(race_id: str, session: Session = Depends(get_session)):
    if not saved.RACE_ID.fullmatch(race_id):
        raise HTTPException(status_code=422, detail="invalid race_id")
    race = queries.get_race(session, race_id)
    if race is None:
        raise HTTPException(status_code=404, detail="race not found")
    now = dt.datetime.now(dt.UTC)
    return read_morning_forecast(
        race, current_entry_keys(session, race_id), queries.race_has_results(session, race_id),
        now=now, obstacle=saved.is_obstacle(race_track_type(race, race_id)),
    )
