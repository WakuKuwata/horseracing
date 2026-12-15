import datetime as dt
from types import SimpleNamespace

import pandas as pd
import pytest
from horseracing_training.source_exclusive180.production import NativeSeed

from scripts.source_exclusive180 import eve_prediction as eve


DAY = dt.date(2026, 11, 29)
NOW = dt.datetime(2026, 11, 28, 22, tzinfo=eve.JST)
RACE_ID = "202605050802"


def _row(rid, number, **values):
    return {
        "race_id": rid,
        "race_date": DAY.isoformat(),
        "horse_id": f"202400000{number}",
        "horse_number": number,
        "race_number": int(rid[-2:]),
        "entry_status": "started",
        "track_type": "芝",
        "venue_code": "05",
        "distance": 1600,
        "jockey_id": "jrdb:jockey:10001",
        "trainer_id": "jrdb:trainer:10002",
        **values,
    }


def test_market_requires_actual_eve_observation_and_exact_roster():
    field = {n: _row(RACE_ID, n) for n in (1, 2)}
    quote = {
        "kind": "eve_win_odds",
        "source": "jra_official",
        "source_contract_version": eve.VERSION,
        "source_contract_sha": eve.CONTRACT_SHA,
        "entry_receipt_sha": "e" * 64,
        "quote_kind": "advance",
        "race_id": RACE_ID,
        "race_date": str(DAY),
        "source_url": "https://www.jra.go.jp/JRADB/accessO.html",
        "body_sha256": "a" * 64,
        "observed_at": NOW.isoformat(),
        "official_at": None,
        "rows": [{**row, "win_odds": float(n)} for n, row in field.items()],
    }

    def market(value):
        return eve._market(
            value, field, race_id=RACE_ID, day=DAY, now=NOW, entry_sha="e" * 64
        )

    assert market(quote) == {1: ("started", 1.0), 2: ("started", 2.0)}
    with pytest.raises(eve.EvePredictionNotReady, match="EVE_JRA_QUOTE_FIELD_INVALID"):
        market({**quote, "rows": quote["rows"][:1]})
    with pytest.raises(eve.EvePredictionNotReady, match="EVE_JRA_QUOTE_FIELD_INVALID"):
        market(
            {
                **quote,
                "rows": [
                    quote["rows"][0],
                    {**quote["rows"][1], "horse_id": "2024000003"},
                ],
            }
        )
    with pytest.raises(
        eve.EvePredictionNotReady, match="EVE_JRA_QUOTE_OBSERVATION_INVALID"
    ):
        market({**quote, "observed_at": (NOW + dt.timedelta(hours=3)).isoformat()})


def test_preview_native_features_keep_unknown_race_day_inputs_unknown():
    past_race = "202605050701"
    prior_date = DAY - dt.timedelta(days=1)
    past = [
        _row(
            past_race,
            n,
            race_date=str(prior_date),
            odds=float(n + 2),
            finish_order=n,
            result_status="finished",
        )
        for n in (1, 2)
    ]
    history = SimpleNamespace(raw_rows=pd.DataFrame(past, columns=eve.RAW_COLUMNS))
    entry = {
        "native_rows": [
            _row("202605050801", 4),
            _row(RACE_ID, 1, going="重", weather="雨", weight=499, weight_diff=11),
            _row(RACE_ID, 2, going="重", weather="雨", weight=503, weight_diff=14),
            _row(RACE_ID, 3),
            _row("202605050803", 5),
        ]
    }
    features = eve._feature_rows(
        history,
        entry,
        {1: ("started", 3.2), 2: ("started", 2.4), 3: ("cancelled", None)},
        race_id=RACE_ID,
        day=DAY,
    )

    assert features.horse_number.tolist() == [1, 2]
    assert features.odds.tolist() == [3.2, 2.4]
    assert features.popularity.tolist() == [2, 1]
    assert features.prev_finish.tolist() == [1, 2]
    assert features[["going", "weather", "weight", "weight_diff"]].isna().all().all()
    assert not features[["is_first_race", "is_last_race"]].any().any()

    history.raw_rows.loc[0, "race_date"] = str(DAY)
    with pytest.raises(eve.EvePredictionNotReady, match="EVE_HISTORY_CUTOFF_INVALID"):
        eve._feature_rows(history, entry, {}, race_id=RACE_ID, day=DAY)


def test_forecast_binds_selected_prices_to_features_and_storage(monkeypatch):
    rows = [
        _row(
            RACE_ID,
            n,
            post_time=dt.datetime(2026, 11, 29, 15, tzinfo=eve.JST).isoformat(),
        )
        for n in (1, 2)
    ]
    entry = {
        "status": "COMMITTED",
        "source_contract_version": eve.VERSION,
        "source_contract_sha": eve.CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "decode_profile": "jrdb_canonical",
        "day": str(DAY),
        "raw_sha256": {kind: "a" * 64 for kind in ("BAC", "KYI", "UKC")},
        "observed_at": NOW.isoformat(),
        "native_rows": rows,
        "races": 1,
        "entries": len(rows),
    }
    raw = pd.DataFrame(
        [_row("202605050701", 1, race_date="2026-11-28", odds=4.0)],
        columns=eve.RAW_COLUMNS,
    )
    history = SimpleNamespace(
        raw_rows=raw,
        audit={"raw_rows_sha": "history", "fast_frame_sha": eve.fast_frame_sha(raw)},
    )
    config = {"history_raw_rows_sha": "history"}
    model_shas = [str(seed) for seed in range(15)]
    production = eve.NativeProduction(
        {},
        {"heads": {"win77": "PASS"}},
        config,
        {
            "win77": tuple(
                NativeSeed({"model_sha": key}, None, "") for key in model_shas
            )
        },
        {
            "activation_sha": eve.identity_sha(config),
            "model_shas": {"win77": model_shas},
        },
    )
    runtime = {
        "entry": entry,
        "entry_sha": eve.identity_sha(entry),
        "production": production,
        "config": config,
        "history": history,
    }
    monkeypatch.setattr(
        eve, "_mean", lambda seeds, features: features.odds.to_numpy() / 12
    )
    quote = {
        "kind": "eve_win_odds",
        "source": "jra_official",
        "source_contract_version": eve.VERSION,
        "source_contract_sha": eve.CONTRACT_SHA,
        "entry_receipt_sha": runtime["entry_sha"],
        "quote_kind": "advance",
        "race_id": RACE_ID,
        "race_date": str(DAY),
        "source_url": "https://www.jra.go.jp/JRADB/accessO.html",
        "body_sha256": "b" * 64,
        "observed_at": NOW.isoformat(),
        "rows": [
            {**row, "win_odds": float(n * 3)} for n, row in enumerate(rows, start=1)
        ],
    }
    result = eve.compute_eve_forecast(
        runtime, quote, race_id=RACE_ID, day=DAY, clock=lambda: NOW
    )
    assert result["market_used"] == "jra_official"
    assert [row["win_probability"] for row in result["horses"]] == [0.25, 0.5]
    assert [row["win_odds"] for row in result["horses"]] == [3.0, 6.0]
    assert result["model_audit"]["market_source_sha"] == "b" * 64
    assert len(result["model_audit"]["feature_rows_sha"]) == 64

    monkeypatch.setattr(
        eve,
        "_reference",
        lambda *a, **kw: ({1: ("started", 6.0), 2: ("started", 3.0)}, NOW, "c" * 64),
    )
    proxy = eve.compute_eve_forecast(
        runtime, None, race_id=RACE_ID, day=DAY, clock=lambda: NOW
    )
    assert proxy["market_used"] == "jrdb_reference"
    assert [row["win_probability"] for row in proxy["horses"]] == [0.5, 0.25]
    assert [row["win_odds"] for row in proxy["horses"]] == [None, None]
    assert proxy["model_audit"]["market_source_sha"] == "c" * 64
    assert (
        proxy["model_audit"]["feature_rows_sha"]
        != result["model_audit"]["feature_rows_sha"]
    )

    with pytest.raises(
        eve.EvePredictionNotReady, match="EVE_PREDICTION_REQUIRES_PREVIOUS_DAY"
    ):
        eve.compute_eve_forecast(
            runtime,
            quote,
            race_id=RACE_ID,
            day=DAY,
            clock=lambda: NOW + dt.timedelta(days=1),
        )
