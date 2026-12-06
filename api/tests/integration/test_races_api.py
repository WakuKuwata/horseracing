"""T011 (US1): /health, /races (filter/page/stable order), /races/{id}, 404/422 (SC-001/SC-006)."""

from __future__ import annotations

import datetime

import pytest
from horseracing_db.models import Jockey, RaceHorse, RaceResult
from sqlalchemy import select

from tests._synth import seed_model, seed_race

pytestmark = pytest.mark.integration

_HORSES = {1: {"win": 0.5, "odds": 2.0}, 2: {"win": 0.5, "odds": 3.0}}


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["api_version"] == "v1" and "schema_version" in body


def test_races_filter_and_pagination(client, session):
    seed_model(session)
    for i in range(1, 6):
        seed_race(session, race_id=f"2008060101{i:02d}", race_number=i,
                  race_date=datetime.date(2008, 6, 1), venue_code="05", horses=_HORSES)
    seed_race(session, race_id="200806020101", race_date=datetime.date(2008, 6, 2),
              venue_code="06", horses=_HORSES)

    r = client.get("/api/v1/races", params={"date": "2008-06-01", "venue": "05",
                                            "page": 1, "page_size": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 5 and body["has_next"] is True and len(body["items"]) == 3
    # stable order: all from the filtered date/venue
    assert all(it["venue_code"] == "05" for it in body["items"])
    ids = [it["race_id"] for it in body["items"]]
    assert ids == sorted(ids)  # same date -> race_number/race_id ascending, stable


def test_has_results_flag(client, session):
    """has_results: True once race_results exist (確定後), False while result-pending (確定前)."""
    seed_model(session)
    seed_race(session, race_id="200806010101", race_number=1,
              horses={1: {"win": 0.5, "odds": 2.0, "finish": 1},
                      2: {"win": 0.5, "odds": 3.0, "finish": 2}})  # has results
    seed_race(session, race_id="200806010102", race_number=2, horses=_HORSES)  # pending

    body = client.get("/api/v1/races", params={"date": "2008-06-01", "venue": "05"}).json()
    flags = {it["race_id"]: it["has_results"] for it in body["items"]}
    assert flags["200806010101"] is True
    assert flags["200806010102"] is False

    # detail mirrors the same flag
    assert client.get("/api/v1/races/200806010101").json()["has_results"] is True
    assert client.get("/api/v1/races/200806010102").json()["has_results"] is False


def test_page_size_max_enforced(client):
    r = client.get("/api/v1/races", params={"page_size": 5000})
    assert r.status_code == 422  # exceeds max page_size


def test_race_detail_and_404_422(client, session):
    seed_model(session)
    seed_race(session, race_id="200806010101", horses=_HORSES)
    r = client.get("/api/v1/races/200806010101")
    assert r.status_code == 200
    body = r.json()
    assert body["race_id"] == "200806010101" and len(body["horses"]) == 2
    assert {h["horse_number"] for h in body["horses"]} == {1, 2}

    assert client.get("/api/v1/races/200806019999").status_code == 404   # not found
    assert client.get("/api/v1/races/bad-id").status_code == 422          # bad format


def test_race_detail_uses_official_jockey_display_after_results(client, session):
    race_id = "200806010101"
    seed_model(session)
    seed_race(session, race_id=race_id, horses=_HORSES)
    entry = session.scalar(select(RaceHorse).where(
        RaceHorse.race_id == race_id, RaceHorse.horse_number == 1,
    ))
    session.add(Jockey(jockey_id="01234", jockey_name="出馬表の騎手"))
    session.flush()
    entry.jockey_id = "01234"
    entry.jockey_weight = 58
    session.commit()

    def first_horse():
        return client.get(f"/api/v1/races/{race_id}").json()["horses"][0]

    before = first_horse()
    assert (before["jockey_name"], before["jockey_weight"], before["jockey_id"]) == (
        "出馬表の騎手", 58, "01234",
    )

    session.add(RaceResult(
        race_id=race_id, horse_id=entry.horse_id, finish_order=1,
        jra_jockey_name="確定結果の騎手", jra_jockey_weight=56,
    ))
    session.commit()
    after = first_horse()
    assert (after["jockey_name"], after["jockey_weight"], after["jockey_id"]) == (
        "確定結果の騎手", 56, None,
    )
