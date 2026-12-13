"""Spec 208: the eight-o'clock view prices only the saved forecast at the saved 08:00 quote."""

import datetime as dt
from types import SimpleNamespace

import pytest

from horseracing_api.morning8_odds import Morning8Odds, Morning8OddsRow
from horseracing_api.routers import morning_forecast as route

RACE = "202606050411"
DAY = dt.date(2026, 12, 13)
JST = dt.timezone(dt.timedelta(hours=9))
POST = dt.datetime(2026, 12, 13, 15, 20, tzinfo=JST)
NOW = dt.datetime(2026, 12, 13, 9, 0, tzinfo=JST)
OBSERVED = dt.datetime(2026, 12, 13, 8, 3, tzinfo=JST)
OFFICIAL = dt.datetime(2026, 12, 13, 7, 59, tzinfo=JST)
HORSES = [(f"20201000{n:02d}", n) for n in (1, 2, 3)]
PROBABILITIES = {1: 0.5, 2: 0.3, 3: 0.2}


def forecast(horses=HORSES, computed="2026-12-13T07:34:00+09:00"):
    return {
        "model_version": "jrdb-stable-pl-flat-annual-exposure-specialist-v24",
        "computed_at": computed,
        "horses": [
            {"horse_id": h, "horse_number": n, "win_probability": PROBABILITIES[n],
             "top2_probability": min(1.0, 2 * PROBABILITIES[n]), "top3_probability": min(1.0, 3 * PROBABILITIES[n])}
            for h, n in horses
        ],
    }


def quote(win=None, place_low=None, horses=HORSES, status=None, cancelled=()):
    win = win or {1: 2.0, 2: 4.0, 3: 6.0}
    rows = [Morning8OddsRow(horse_id=h, horse_number=n, entry_status="cancelled" if n in cancelled else "started",
                            win_odds=win.get(n), place_low=(place_low or {}).get(n, 1.2),
                            place_high=(place_low or {}).get(n, 1.2) and 1.5)
            for h, n in horses]
    return Morning8Odds(race_id=RACE, status=status or "available", official_at=OFFICIAL, observed_at=OBSERVED,
                        scheduled_post_at=POST, rows=rows)


@pytest.fixture
def race():
    return SimpleNamespace(race_id=RACE, race_date=DAY, post_time=POST)


@pytest.fixture
def inputs(monkeypatch):
    state = {"forecast": (forecast(), None), "quote": quote()}
    monkeypatch.setattr(route, "load_verified_forecast", lambda *_, **__: state["forecast"])
    monkeypatch.setattr(route, "read_snapshot", lambda *_, **__: state["quote"])
    return state


def read(race, current=frozenset(HORSES), *, has_results=False, now=NOW, obstacle=False):
    return route.read_morning_forecast(race, set(current), has_results, now=now, obstacle=obstacle)


def test_available_prices_saved_forecast_at_the_0800_quote(race, inputs):
    result = read(race)
    assert result.status == "available"
    assert result.logic_version == route.LOGIC_VERSION
    assert not result.logic_version.startswith("jrdb-stable-slot-v1;")
    # computed_at is the forecast's own computation time, never the request time
    assert result.computed_at == dt.datetime.fromisoformat("2026-12-13T07:34:00+09:00")
    assert result.odds_official_at == OFFICIAL and result.odds_observed_at == OBSERVED
    assert [h.horse_number for h in result.horses] == [1, 2, 3]
    assert [h.expected_return for h in result.horses] == [1.0, 1.2, 1.2]
    assert [h.odds_used for h in result.horses] == [2.0, 4.0, 6.0]
    # exactly at the threshold is not above it (Decimal, like the slot records)
    assert [h.exceeds_threshold for h in result.horses] == [False, False, False]
    assert result.horses[1].top3_prob == pytest.approx(0.9)
    assert all(h.expected_return_mix is None for h in result.horses)
    assert read(race) == result  # same saved inputs → same answer, nothing derived from the clock


def test_place_prices_missing_do_not_hide_the_win_view(race, inputs):
    inputs["quote"] = quote(place_low={1: None}, status="partial")
    assert read(race).status == "available"


@pytest.mark.parametrize("win", [{1: 2.0, 2: 4.0}, {}])
def test_any_missing_win_price_withholds_the_whole_view(race, inputs, win):
    inputs["quote"] = quote(win=win or {1: None, 2: None, 3: None}, status="partial")
    assert read(race).reason == "win_odds_incomplete"


def test_scope_and_timing(race, inputs):
    assert read(race, obstacle=True).reason == "not_flat"
    assert read(race, has_results=True).reason == "post_passed"
    assert read(race, now=POST).reason == "post_passed"
    inputs["forecast"] = (forecast(computed="2026-12-13T08:10:00+09:00"), None)
    assert read(race).reason == "forecast_after_odds"


@pytest.mark.parametrize("problem,reason", [("not_saved", "forecast_unavailable"), ("invalid_snapshot", "forecast_invalid")])
def test_forecast_problems(race, inputs, problem, reason):
    inputs["forecast"] = (None, problem)
    assert read(race).reason == reason


def test_snapshot_unavailable_is_never_replaced_by_another_quote(race, inputs):
    inputs["quote"] = Morning8Odds(race_id=RACE, status="unavailable", reason="not_saved")
    assert read(race).reason == "snapshot_unavailable"


def test_field_must_match_across_forecast_current_and_quote(race, inputs):
    # a horse cancelled after 08:00: the current field shrinks, nothing is re-normalised
    assert read(race, current=HORSES[:2]).reason == "field_changed"
    # cancelled already in the 08:00 quote but still in the forecast
    inputs["quote"] = quote(cancelled={3})
    assert read(race).reason == "field_changed"
    # the forecast lacks a horse the quote and the field have
    inputs["quote"] = quote()
    inputs["forecast"] = (forecast(horses=HORSES[:2]), None)
    assert read(race).reason == "field_changed"
    # same ids, a different horse number
    inputs["forecast"] = (forecast(), None)
    moved = [HORSES[0], HORSES[1], (HORSES[2][0], 4)]
    PROBABILITIES[4] = 0.2
    try:
        assert read(race, current=moved).reason == "field_changed"
    finally:
        del PROBABILITIES[4]


def test_route_is_registered_without_import_cycles():
    from horseracing_api.app import app

    assert "/api/v1/races/{race_id}/morning-forecast" in app.openapi()["paths"]
