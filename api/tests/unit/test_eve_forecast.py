import datetime as dt
import json
from types import SimpleNamespace

import pytest
from horseracing_eval.eve_forecast import JST, SCHEMA, preview_path, read_preview
from horseracing_eval.source_exclusive180 import digest

from horseracing_api.routers import eve_forecast as routes

DAY = dt.date(2026, 11, 29)
RID = "202605050812"


@pytest.fixture
def forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "ROOT", tmp_path)
    monkeypatch.setattr(routes, "get_race", lambda _session, _rid: SimpleNamespace(race_date=DAY))
    monkeypatch.setattr(routes, "read_preview", lambda path, day, rid, **_: read_preview(
        path, day, rid, now=dt.datetime(2026, 11, 28, 22, 30, tzinfo=JST),
    ))
    path = preview_path(tmp_path, DAY, RID)
    path.parent.mkdir(parents=True)
    data = {
        "schema_version": SCHEMA,
        "race_id": RID,
        "race_date": DAY.isoformat(),
        "computed_at": dt.datetime(2026, 11, 28, 21, 3, tzinfo=JST).isoformat(),
        "odds_observed_at": dt.datetime(2026, 11, 28, 21, 2, tzinfo=JST).isoformat(),
        "odds_display_time": "21時01分現在オッズ",
        "odds_official_at": None,
        "odds_kind": "advance",
        "market_used": "jra_official",
        "model_version": "native-test",
        "horses": [
            {"horse_id": f"202100000{n}", "horse_number": n, "horse_name": f"馬{n}",
             "win_odds": float(n + 2), "win_probability": 0.5}
            for n in (1, 2)
        ],
    }
    return data, path


def test_reads_approved_preview_with_timing(forecast):
    data, path = forecast
    path.write_text(json.dumps({**data, "forecast_sha": digest(data)}, ensure_ascii=False))
    result = routes.eve_forecast(RID, session=None)
    assert result.status == "ready"
    assert result.odds_display_time == "21時01分現在オッズ"
    assert result.odds_official_at is None
    assert [row.win_odds for row in result.horses] == [3.0, 4.0]
    assert [row.horse_id for row in result.horses] == ["2021000001", "2021000002"]


def test_rejects_same_day_odds_and_corrupt_files(forecast):
    data, path = forecast
    data["odds_observed_at"] = dt.datetime.combine(DAY, dt.time(8), JST).isoformat()
    path.write_text(json.dumps({**data, "forecast_sha": digest(data)}, ensure_ascii=False))
    assert routes.eve_forecast(RID, session=None).reason == "invalid_snapshot"
    path.write_text("{}")
    assert routes.eve_forecast(RID, session=None).reason == "invalid_snapshot"
    path.unlink()
    assert routes.eve_forecast(RID, session=None).reason == "not_saved"


def test_reference_mode_serves_no_jra_win_odds(forecast):
    data, path = forecast
    data["market_used"] = "jrdb_reference"
    for key in ("odds_kind", "odds_observed_at", "odds_display_time"):
        data[key] = None
    for row in data["horses"]:
        row["win_odds"] = None
    path.write_text(json.dumps({**data, "forecast_sha": digest(data)}, ensure_ascii=False))
    result = routes.eve_forecast(RID, session=None)
    assert result.status == "ready"
    assert result.market_used == "jrdb_reference"
    assert all(row.win_odds is None for row in result.horses)
