import datetime as dt
import hashlib
import json
from types import SimpleNamespace

import pytest
from horseracing_eval import stable_forecast as saved
from horseracing_eval.source_exclusive180 import CONTRACT_SHA, VERSION, digest

from horseracing_api.routers import races
from horseracing_api.routers import stable_forecast as route
from horseracing_api.stable_forecast_odds import Prices, Quote


RACE = "202605050905"
DAY = dt.date(2026, 11, 30)


def snapshot(*, starters=7, declared=7, depth=None):
    value = {
        "schema_version": saved.SCHEMA,
        "model_version": saved.MODEL,
        "release_sha": "a" * 64,
        "input_sha": "b" * 64,
        "race_date": DAY.isoformat(),
        "race_id": RACE,
        "input_as_of": "2026-11-30T08:30:00+09:00",
        "computed_at": "2026-11-30T08:31:00+09:00",
        "post_at": "2026-11-30T10:30:00+09:00",
        "declared_count": declared,
        "place_depth": depth,
        "horses": [
            {"horse_id": str(i).zfill(10), "horse_number": i, **{
                field: n / starters for n, field in enumerate(saved.PROBABILITIES, 1)
            }}
            for i in range(1, starters + 1)
        ],
    }
    return {**value, "forecast_sha": digest(value)}


@pytest.mark.parametrize("starters,declared,depth", [(7, 7, None), (7, 8, None), (8, 8, 3), (4, 4, None)])
def test_place_scope_uses_roster_with_no_market_fields(monkeypatch, starters, declared, depth):
    value = snapshot(starters=starters, declared=declared, depth=depth)
    now = dt.datetime.fromisoformat("2026-11-30T09:00:00+09:00")
    saved.validate_forecast(value, DAY, RACE, now=now)
    monkeypatch.setattr(route, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=None))
    monkeypatch.setattr(saved, "read_forecast", lambda *_, **__: value)
    monkeypatch.setattr(saved, "active_release", lambda *_, **__: None)
    monkeypatch.setattr(route, "_verify_inputs", lambda *_: None)
    monkeypatch.setattr(route, "latest_quote", lambda *_, **__: None)
    field = {(row["horse_id"], row["horse_number"]) for row in value["horses"]}
    monkeypatch.setattr(route, "current_entry_keys", lambda *_: field)
    result = route.stable_forecast(RACE, None)
    assert result.status == "ready"
    assert result.place_depth == depth
    assert all(row.place_probability == (depth / starters if depth else None) for row in result.horses)
    assert all(row.win_expected_return is None and row.place_expected_return_low is None
               for row in result.horses)
    field.pop()
    result = route.stable_forecast(RACE, None)
    assert result.status == "unavailable"
    assert result.reason == "field_changed" and result.horses == []


def test_place_scope_does_not_guess_when_prior_declarations_might_have_eight():
    now = dt.datetime.fromisoformat("2026-11-30T09:00:00+09:00")
    with pytest.raises(ValueError, match="STABLE_PLACE_DEPTH_INVALID"):
        saved.validate_forecast(snapshot(declared=8, depth=2), DAY, RACE, now=now)


def write_native_track(tmp_path, track_type="障", receipt_root="artifacts/source-exclusive180/service"):
    entry = {"status": "COMMITTED", "day": DAY.isoformat(), "decode_profile": "jrdb_canonical",
             "source_contract_version": VERSION, "source_contract_sha": CONTRACT_SHA,
             "legacy_mapping_dependency": False,
             "native_rows": [{"race_id": RACE, "track_type": track_type}]}
    receipt = tmp_path / receipt_root / DAY.isoformat() / "entry-receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(entry))
    activation = {"status": "ACTIVE", "source_contract_version": VERSION, "source_contract_sha": CONTRACT_SHA,
                  "entry_receipts": {DAY.isoformat(): {"path": str(receipt), "semantic_sha": digest(entry),
                                                      "file_sha": hashlib.sha256(receipt.read_bytes()).hexdigest()}}}
    config = tmp_path / "config/source-exclusive-model180.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({**activation, "activation_sha": digest(activation)}))
    return receipt


@pytest.mark.parametrize("receipt_root", ["artifacts/source-exclusive180/service", "artifacts/jrdb-morning184/runs"])
def test_detail_uses_signed_jrdb_track_instead_of_stale_database_type(monkeypatch, tmp_path, receipt_root):
    monkeypatch.delenv("HORSERACING_SOURCE180_MODEL_CONFIG", raising=False)
    monkeypatch.setattr(route, "ROOT", tmp_path)
    row = SimpleNamespace(race_id=RACE, race_date=DAY, venue_code="05", race_number=5,
                          race_name="京都ジャンプステークス", race_class="JG3", distance=3000,
                          track_type="芝", post_time=None)
    monkeypatch.setattr(races, "get_race", lambda *_: row)
    monkeypatch.setattr(races, "race_horses", lambda *_: [])
    monkeypatch.setattr(races, "race_has_results", lambda *_: False)
    receipt = write_native_track(tmp_path, receipt_root=receipt_root)
    assert races.race_detail(RACE, None).track_type == "障"

    receipt.write_text(receipt.read_text().replace("COMMITTED", "INVALID"))
    assert races.race_detail(RACE, None).track_type == "芝"


def test_obstacle_route_uses_only_own_activation_and_track_bound_proof(monkeypatch, tmp_path):

    value = {**snapshot(), "model_version": saved.OBSTACLE_MODEL, "track_code": 3}
    proof = {"release_sha": value["release_sha"], "as_of": value["input_as_of"],
             "target_market_prices_used": False, "previous_runs_sha": "b" * 64, "track_code": 3}
    proof["input_sha"] = digest(proof)
    value["input_sha"] = proof["input_sha"]
    value["forecast_sha"] = digest({k: v for k, v in value.items() if k != "forecast_sha"})
    path = saved.forecast_path(tmp_path, DAY, RACE, model=saved.OBSTACLE_MODEL)
    directory = path.parent / "inputs"
    directory.mkdir(parents=True)
    path.write_text(json.dumps(value))
    proof_path = directory / f"{value['input_sha']}.json"
    proof_path.write_text(json.dumps(proof))
    race = SimpleNamespace(race_date=DAY, post_time=None, track_type="芝")
    monkeypatch.delenv("HORSERACING_SOURCE180_MODEL_CONFIG", raising=False)
    monkeypatch.setattr(route, "ROOT", tmp_path)
    receipt = write_native_track(tmp_path)
    monkeypatch.setattr(route, "get_race", lambda *_: race)
    monkeypatch.setattr(route, "latest_quote", lambda *_, **__: None)
    monkeypatch.setattr(route, "current_entry_keys", lambda *_: {
        (row["horse_id"], row["horse_number"]) for row in value["horses"]
    })
    assert route.stable_forecast(RACE, None).reason == "not_saved"

    release = {"model_version": saved.OBSTACLE_MODEL, "track_code": 3, "release_sha": value["release_sha"],
               "activated_at": "2026-11-29T15:00:00+09:00", "effective_date": DAY.isoformat()}
    saved.obstacle_activation_path(tmp_path).write_text(json.dumps({**release, "active_sha": digest(release)}))
    monkeypatch.setattr(saved, "release_for", lambda *_, **__: None)
    ready = route.stable_forecast(RACE, None)
    assert ready.status == "ready" and ready.model_version == saved.OBSTACLE_MODEL
    assert ready.place_depth is None and ready.horses[0].top2_probability == 2 / 7

    receipt.unlink()
    assert route.stable_forecast(RACE, None).reason == "not_saved"
    race.track_type = "障害"
    wrong = {**proof, "track_code": 1}
    wrong["input_sha"] = digest({k: v for k, v in wrong.items() if k != "input_sha"})
    (directory / f"{wrong['input_sha']}.json").write_text(json.dumps(wrong))
    value["input_sha"] = wrong["input_sha"]
    value["forecast_sha"] = digest({k: v for k, v in value.items() if k != "forecast_sha"})
    path.write_text(json.dumps(value))
    assert route.stable_forecast(RACE, None).reason == "invalid_snapshot"


def test_quote_changes_only_returns(monkeypatch):
    value = snapshot(starters=8, declared=8, depth=3)
    field = {(r["horse_id"], r["horse_number"]) for r in value["horses"]}
    official = dt.datetime.fromisoformat("2026-11-30T09:10:00+09:00")
    monkeypatch.setattr(route, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=None))
    monkeypatch.setattr(saved, "read_forecast", lambda *_, **__: value)
    monkeypatch.setattr(saved, "active_release", lambda *_, **__: None)
    monkeypatch.setattr(route, "_verify_inputs", lambda *_: None)
    monkeypatch.setattr(route, "current_entry_keys", lambda *_: field)
    quote = Quote(official, official, {key: Prices(4, 2, 5) for key in field})
    monkeypatch.setattr(route, "latest_quote", lambda *_, **__: quote)
    first = route.stable_forecast(RACE, None)
    horse = first.horses[0]
    assert horse.win_expected_return == .5
    assert horse.place_expected_return_low == .75
    assert horse.place_expected_return_high == 1.875
    assert first.odds_official_at == official

    later = official + dt.timedelta(minutes=5)
    quote = Quote(later, later, {key: Prices(8, None, None) for key in field})
    second = route.stable_forecast(RACE, None)
    assert second.horses[0].win_expected_return == 1
    assert second.horses[0].place_expected_return_low is None
    assert second.odds_official_at == later
    assert first.input_as_of == second.input_as_of and first.model_version == second.model_version
    exclude = {"win_expected_return", "place_expected_return_low", "place_expected_return_high"}
    assert [h.model_dump(exclude=exclude) for h in first.horses] == [
        h.model_dump(exclude=exclude) for h in second.horses
    ]


def test_activation_keeps_pre_activation_races_on_their_original_version(monkeypatch):
    def at(hour):
        return dt.datetime.combine(DAY, dt.time(hour), saved.JST)

    before = snapshot()
    after = {**before, "release_sha": "c" * 64, "model_version": saved.REFINED_MODEL}
    day = SimpleNamespace(race_date=DAY, post_time=at(9))
    monkeypatch.setattr(route, "get_race", lambda *_: day)
    monkeypatch.setattr(saved, "active_release", lambda *_, **__: {
        "model_version": saved.REFINED_MODEL, "release_sha": "c" * 64, "activated_at": at(10).isoformat(),
    })
    monkeypatch.setattr(saved, "read_forecast",
                        lambda path, *_, **__: after if path.parent.name == saved.REFINED_MODEL else before)
    monkeypatch.setattr(route, "_verify_inputs", lambda *_: None)
    monkeypatch.setattr(route, "current_entry_keys",
                        lambda *_: {(h["horse_id"], h["horse_number"]) for h in before["horses"]})
    monkeypatch.setattr(route, "latest_quote", lambda *_, **__: None)
    assert route.stable_forecast(RACE, None).model_version == saved.MODEL
    day.post_time = at(11)
    assert route.stable_forecast(RACE, None).model_version == saved.REFINED_MODEL
    after["release_sha"] = "d" * 64
    assert route.stable_forecast(RACE, None).reason == "invalid_snapshot"


def test_turf_activation_selects_the_release_by_meeting_date(tmp_path):
    activation = dt.datetime.combine(DAY, dt.time(15), saved.JST)
    effective = DAY + dt.timedelta(days=1)
    now = activation + dt.timedelta(hours=20)
    base = saved.artifact_root(tmp_path)
    base.mkdir(parents=True)

    def write(path, body):
        import json

        path.write_text(json.dumps({**body, "active_sha": digest(body)}))

    write(base / "active.json", {
        "model_version": saved.REFINED_MODEL,
        "activated_at": (activation - dt.timedelta(days=1)).isoformat(),
        "release_sha": "b" * 64,
    })
    write(saved.turf_activation_path(tmp_path), {
        "model_version": saved.TURF_MODEL,
        "activated_at": activation.isoformat(),
        "effective_date": effective.isoformat(),
        "release_sha": "c" * 64,
        "base_release_sha": "b" * 64,
    })
    assert saved.release_for(tmp_path, DAY, now=now)["model_version"] == saved.REFINED_MODEL
    assert saved.release_for(tmp_path, effective, now=now)["model_version"] == saved.TURF_MODEL
    write(saved.surface_activation_path(tmp_path), {
        "model_version": saved.SURFACE_MODEL,
        "activated_at": (activation + dt.timedelta(minutes=15)).isoformat(),
        "effective_date": effective.isoformat(),
        "release_sha": "d" * 64,
        "base_release_sha": "b" * 64,
        "turf_release_sha": "c" * 64,
    })
    assert saved.release_for(tmp_path, DAY, now=now)["model_version"] == saved.REFINED_MODEL
    assert saved.release_for(tmp_path, effective, now=now)["model_version"] == saved.SURFACE_MODEL
    write(saved.distance_activation_path(tmp_path), {
        "model_version": saved.DISTANCE_MODEL,
        "activated_at": (activation + dt.timedelta(minutes=30)).isoformat(),
        "effective_date": effective.isoformat(),
        "release_sha": "e" * 64,
        "base_release_sha": "b" * 64,
        "surface_release_sha": "d" * 64,
    })
    assert saved.release_for(tmp_path, DAY, now=now)["model_version"] == saved.REFINED_MODEL
    assert saved.release_for(tmp_path, effective, now=now)["model_version"] == saved.DISTANCE_MODEL
    season = {
        "model_version": saved.SEASON_MODEL,
        "activated_at": (activation + dt.timedelta(minutes=40)).isoformat(),
        "effective_date": (effective + dt.timedelta(days=1)).isoformat(),
        "release_sha": "f" * 64,
        "base_release_sha": "b" * 64,
        "distance_release_sha": "e" * 64,
    }
    write(saved.season_activation_path(tmp_path), season)
    assert saved.release_for(tmp_path, effective, now=now)["model_version"] == saved.DISTANCE_MODEL
    assert saved.release_for(tmp_path, effective + dt.timedelta(days=1), now=now)["model_version"] == saved.SEASON_MODEL
    identity = {
        "model_version": saved.TURF_IDENTITY_MODEL,
        "activated_at": (activation + dt.timedelta(minutes=50)).isoformat(),
        "effective_date": (effective + dt.timedelta(days=2)).isoformat(),
        "release_sha": "e1" * 32,
        "base_release_sha": "b" * 64,
        "season_release_sha": "f" * 64,
    }
    write(saved.turf_identity_activation_path(tmp_path), identity)
    assert saved.release_for(tmp_path, effective + dt.timedelta(days=1), now=now)["model_version"] == saved.SEASON_MODEL
    assert saved.release_for(tmp_path, effective + dt.timedelta(days=2), now=now)["model_version"] == saved.TURF_IDENTITY_MODEL
    write(saved.turf_identity_activation_path(tmp_path), {**identity, "season_release_sha": "a" * 64})
    with pytest.raises(ValueError, match="STABLE_TURF_IDENTITY_PARENT_RELEASE_CHANGED"):
        saved.release_for(tmp_path, effective + dt.timedelta(days=2), now=now)
    saved.turf_identity_activation_path(tmp_path).rename(base / "turf-identity-activation-backup.json")
    write(saved.season_activation_path(tmp_path), {**season, "distance_release_sha": "a" * 64})
    with pytest.raises(ValueError, match="STABLE_SEASON_PARENT_RELEASE_CHANGED"):
        saved.release_for(tmp_path, effective + dt.timedelta(days=1), now=now)
    saved.season_activation_path(tmp_path).rename(base / "season-activation-backup.json")
    saved.distance_activation_path(tmp_path).rename(base / "distance-activation-backup.json")
    assert saved.release_for(tmp_path, effective, now=now)["model_version"] == saved.SURFACE_MODEL
    saved.surface_activation_path(tmp_path).rename(base / "surface-activation-backup.json")
    assert saved.release_for(tmp_path, effective, now=now)["model_version"] == saved.TURF_MODEL
    saved.turf_activation_path(tmp_path).rename(base / "turf-activation-backup.json")
    assert saved.release_for(tmp_path, effective, now=now)["model_version"] == saved.REFINED_MODEL
