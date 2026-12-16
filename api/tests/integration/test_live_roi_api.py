"""222: GET /api/v1/limited/races/{race_id} — DB の今のオッズと観測時刻を使うこと。"""

from __future__ import annotations

import datetime as dt

import pytest
from horseracing_db.enums import EntryStatus
from horseracing_db.models import Race, RaceHorse
from sqlalchemy import update

from horseracing_api import limited
from tests._synth import seed_model, seed_race
from tests.unit.test_live_roi import DAY, HORSES, NOW, ODDS, RACE, values, write

pytestmark = pytest.mark.integration
URL = f"/api/v1/limited/races/{RACE}"


@pytest.fixture
def seeded(session, tmp_path, monkeypatch):
    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz)

    seed_model(session)
    seed_race(
        session, race_id=RACE, race_date=DAY,
        horses={n: {"win": 0.2, "odds": o} for n, o in zip(HORSES, ODDS, strict=True)},
    )
    session.execute(
        update(Race).where(Race.race_id == RACE)
        .values(win_odds_observed_at=NOW - dt.timedelta(minutes=2))
    )
    session.execute(
        update(RaceHorse).where(RaceHorse.race_id == RACE, RaceHorse.horse_number == 3)
        .values(odds=6.0)
    )
    session.commit()
    write(tmp_path)
    monkeypatch.setattr(limited, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(limited.dt, "datetime", Clock)


def test_uses_db_odds_and_their_observation_time(client, seeded):
    body = client.get(URL).json()
    assert body["status"] == "available" and body["current_reason"] is None
    assert dt.datetime.fromisoformat(body["current_at"]) == NOW - dt.timedelta(minutes=2)
    now_odds = [2.0, 4.5, 6.0, 14.0, 40.0]
    assert [h["odds"] for h in body["current"]] == now_odds
    assert [h["ev"] for h in body["current"]] == pytest.approx(values(now_odds)[1])
    assert [h["odds"] for h in body["horses"]] == ODDS


def test_scratched_horse_withholds_current_values(client, session, seeded):
    session.execute(
        update(RaceHorse).where(RaceHorse.race_id == RACE, RaceHorse.horse_number == 8)
        .values(entry_status=EntryStatus.CANCELLED)
    )
    session.commit()
    body = client.get(URL).json()
    assert body["current"] == [] and body["current_reason"] == "field_changed"


def test_errors(client, seeded):
    assert client.get("/api/v1/limited/races/abc").json()["code"] == "invalid_race_id"
    r = client.get("/api/v1/limited/races/209901010101")
    assert r.status_code == 404 and r.json()["code"] == "race_not_found"
