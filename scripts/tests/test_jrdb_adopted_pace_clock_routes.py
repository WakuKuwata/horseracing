import datetime as dt
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast, stable_slots as slots

from scripts import jrdb_archive200
from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests.test_jrdb_adopted_draw_and_idm_routes import (
    BASELINE_SHA,
    DAY,
    DIRT,
    DRAW_SHA,
    JUMP,
    MISSING_IDM,
    NOW,
    PARTIAL_FIELD,
    POST,
    TURF_SHA,
    activate,
    draw_activation,
    flat_parents,
    obstacle_manifests,
    roster,
    stronger_first,
    uniform,
)


PACE_SHA = "1" * 64


def pace_activation(root, *, effective=DAY, draw_sha=DRAW_SHA, base_sha=BASELINE_SHA):
    return activate(forecast.dirt_pace_activation_path(root), forecast.DIRT_PACE_MODEL, PACE_SHA,
                    effective=effective, base_release_sha=base_sha,
                    dirt_draw_release_sha=draw_sha)


def clock_activation(root, v1, v2, *, effective=DAY, base_sha=None, idm_sha=None):
    manifest = common.seal({
        "model": forecast.OBSTACLE_CLOCK_MODEL, "model_year": DAY.year,
        "track_code": forecast.OBSTACLE_TRACK_CODE, "base_release_sha": v1["release_sha"],
        "parent_release_sha": v2["release_sha"],
    }, "release_sha")
    common.write(forecast.obstacle_clock_release_path(root), manifest)
    active = activate(forecast.obstacle_clock_activation_path(root), forecast.OBSTACLE_CLOCK_MODEL,
                      manifest["release_sha"], effective=effective,
                      base_release_sha=base_sha or v1["release_sha"],
                      obstacle_idm_release_sha=idm_sha or v2["release_sha"],
                      track_code=forecast.OBSTACLE_TRACK_CODE)
    return manifest, active


def stub_package(monkeypatch, module, **members):
    fake = SimpleNamespace(**members)
    monkeypatch.setitem(sys.modules, f"scripts.jrdb_archive200.{module}", fake)
    monkeypatch.setattr(jrdb_archive200, module, fake, raising=False)


def read(root, race, model):
    path = forecast.forecast_path(root, DAY, race, model=model)
    return forecast.read_forecast(path, DAY, race, now=NOW)


def stronger_second():
    values = uniform()
    values[:2, :] += [[-.015], [.015]]
    return values


def test_pace_activation_requires_draw_and_its_base(tmp_path):
    flat_parents(tmp_path)
    draw = draw_activation(tmp_path)
    following = DAY + dt.timedelta(days=1)
    pace = pace_activation(tmp_path, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == draw
    assert forecast.release_for(tmp_path, following, now=NOW) == pace

    for wrong in ({"draw_sha": TURF_SHA}, {"base_sha": TURF_SHA}):
        pace_activation(tmp_path, **wrong)
        with pytest.raises(ValueError, match="STABLE_DIRT_PACE_PARENT_RELEASE_CHANGED"):
            forecast.release_for(tmp_path, DAY, now=NOW)

    forecast.dirt_pace_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, following, now=NOW) == draw


def test_obstacle_clock_activation_requires_idm_and_its_base(tmp_path):
    v1, v2, _, idm = obstacle_manifests(tmp_path)
    following = DAY + dt.timedelta(days=1)
    _, clock = clock_activation(tmp_path, v1, v2, effective=following)
    assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == idm
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == clock

    for wrong in ({"idm_sha": TURF_SHA}, {"base_sha": TURF_SHA}):
        clock_activation(tmp_path, v1, v2, **wrong)
        with pytest.raises(ValueError, match="STABLE_OBSTACLE_CLOCK_PARENT_RELEASE_CHANGED"):
            forecast.obstacle_release_for(tmp_path, DAY, now=NOW)

    forecast.obstacle_clock_activation_path(tmp_path).unlink()
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == idm


def test_pace_publisher_stages_v9_from_v8_and_keeps_out_of_scope(monkeypatch, tmp_path):
    flat_parents(tmp_path)
    draw = draw_activation(tmp_path)
    pace = pace_activation(tmp_path)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    far_dirt, turf = "202605050107", "202605050108"
    rows = roster([(DIRT, 2, 8, 8), (far_dirt, 2, 8, 8), (turf, 1, 8, 8)])
    rows["distance"] = rows.race_id.map({DIRT: 1600, far_dirt: 1801, turf: 1600})
    posts = dict.fromkeys(rows.race_id.unique(), POST)
    declared = dict.fromkeys(posts, 8)

    base_path = forecast.refined_release_path(tmp_path)
    spec = common.write(base_path.with_name("model-inputs.json"), {
        "categorical": publisher.rank.CATEGORICAL, "numeric": [], "temperatures": [1., 1., 1.],
    })
    model_file = base_path.with_name("model.txt")
    model_file.write_text("fixture")
    base = {"model": forecast.REFINED_MODEL, "model_year": DAY.year, "release_sha": BASELINE_SHA,
            "history_release_sha": TURF_SHA, "files": {p.name: common.file_sha(p) for p in (spec, model_file)}}
    monkeypatch.setattr(publisher, "_sealed", lambda path, _: base if path == base_path else {"release_sha": TURF_SHA})
    monkeypatch.setattr(publisher, "_history_with_form", lambda *_: (rows, [], BASELINE_SHA, None))
    monkeypatch.setattr(publisher.lgb, "Booster", lambda **_: SimpleNamespace(feature_name=lambda: publisher.rank.CATEGORICAL))
    monkeypatch.setattr(publisher, "_predict", lambda *_: np.tile(uniform(), (3, 1)))
    monkeypatch.setattr(publisher, "import_module", lambda *_args, **_kwargs: SimpleNamespace(pending=lambda *_: (None, set())))
    draw_values = np.vstack((stronger_first(), uniform(), uniform()))

    def adopt(root, receipt, parent, frame, sizes, incumbent, *, on_fallback):
        assert (root, receipt, parent) == (tmp_path, pace, draw)
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(incumbent, draw_values)
        result = incumbent.copy()
        middle = frame.track_code.eq(2) & frame.distance.between(1401, 1800)
        result[middle.to_numpy()] = stronger_second()
        on_fallback({})
        return result

    for module, mix in {
        "stable_turf_release": lambda *args: args[-1],
        "stable_dirt_release": lambda *args, **_: (args[-3], []),
        "stable_dirt_distance_release": lambda *args: args[-1],
        "stable_dirt_season_release": lambda *args: args[-2],
        "stable_turf_identity_release": lambda *args: args[-1],
        "stable_dirt_draw_release": lambda *args, **_: draw_values,
        "stable_dirt_pace_release": adopt,
    }.items():
        stub_package(monkeypatch, module, mix=mix)

    result = publisher._publish_flat(DAY, rows, posts, declared, {}, NOW, NOW, lambda: NOW,
                                     stage_refined=False, runs=tmp_path)
    assert result["races_written"] == 3
    for rid in posts:
        v8 = read(tmp_path, rid, forecast.DIRT_DRAW_MODEL)
        v9 = read(tmp_path, rid, forecast.DIRT_PACE_MODEL)
        assert (v8["release_sha"], v9["release_sha"]) == (DRAW_SHA, PACE_SHA)
        assert (v8["horses"] == v9["horses"]) is (rid != DIRT)
    assert read(tmp_path, DIRT, forecast.DIRT_PACE_MODEL)["horses"][0]["win_probability"] == stronger_second()[0, 0]


def test_v9_slot_receipt_remains_readable_after_v8_rollback(monkeypatch, tmp_path):
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    pace_activation(tmp_path)
    common.write(slots.activation_path(tmp_path), slots.seal({
        "schema_version": slots.SCHEMA, "activated_at": NOW.isoformat(),
    }, "activation_sha"))
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    rows = roster([(DIRT, 2, 8, 8)])
    for model, sha, values in ((forecast.DIRT_DRAW_MODEL, DRAW_SHA, stronger_first()),
                               (forecast.DIRT_PACE_MODEL, PACE_SHA, stronger_second())):
        assert publisher._write_forecasts(DAY, rows, values, model, sha, {DIRT}, {DIRT: POST},
                                          {DIRT: 8}, NOW, {}, [], BASELINE_SHA, lambda: NOW,
                                          dirt_cards=None) == 1
    official = POST - dt.timedelta(minutes=90)
    observed = official + dt.timedelta(seconds=25)
    quote = {
        "schema_version": "jra-official-win-place-snapshot-v1", "event_key": "pace-fixture",
        "nominal_offset_minutes": 90, "kind": "win_place_odds", "source": "jra_official",
        "source_contract_version": slots.source.VERSION, "source_contract_sha": slots.source.CONTRACT_SHA,
        "race_id": DIRT, "race_date": DAY.isoformat(), "official_at": official.isoformat(),
        "observed_at": observed.isoformat(), "scheduled_post_at": POST.isoformat(),
        "rows": [{"horse_id": row.horse_id, "horse_number": row.horse_number,
                  "values": {"entry_status": "started", "win_odds": 8, "place_low": 2, "place_high": 3}}
                 for row in rows.itertuples()],
    }
    decided = observed + dt.timedelta(seconds=2)
    issued = slots.build(tmp_path, DAY, DIRT, 90, quote, decided=decided)
    assert issued["model_version"] == forecast.DIRT_PACE_MODEL
    assert issued["rows"][0]["win_expected_return"] == pytest.approx(stronger_second()[0, 0] * 8)
    receipt = common.write(tmp_path / "pace-fixture" / slots.DECISION, issued, immutable=True)

    forecast.dirt_pace_activation_path(tmp_path).unlink()
    assert slots.read_decision(tmp_path, receipt, DAY, DIRT, 90, now=decided) == issued
    restored = slots.read_probability(tmp_path, DAY, DIRT, now=decided)
    assert restored["release_sha"] == DRAW_SHA
    assert restored["horses"][0]["win_probability"] == stronger_first()[0, 0]


@pytest.fixture
def published_clock(monkeypatch, tmp_path):
    v1, v2, _, _ = obstacle_manifests(tmp_path)
    v3, _ = clock_activation(tmp_path, v1, v2)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    rows = roster([(JUMP, 3, 8, 8), (MISSING_IDM, 3, 8, 8), (PARTIAL_FIELD, 3, 8, 7)])
    posts = dict.fromkeys(rows.race_id.unique(), POST)
    declared = dict.fromkeys(posts, 8)
    proofs = [{"recent_formal_sed": [], "previous_runs_sha": BASELINE_SHA, "source_example": f"v{i}"}
              for i in (1, 2, 3)]
    immutable = {}
    for model, release, parent, proof in ((forecast.OBSTACLE_MODEL, v1, uniform(), proofs[0]),
                                          (forecast.OBSTACLE_IDM_MODEL, v2, stronger_first(), proofs[1])):
        assert publisher._write_obstacle_forecast(
            DAY, rows.loc[rows.race_id.eq(JUMP)], parent, proof, model, release["release_sha"],
            {JUMP}, posts, declared, NOW, {}, lambda: NOW,
        ) == 1
        path = forecast.forecast_path(tmp_path, DAY, JUMP, model=model)
        immutable[path] = path.read_bytes()

    calls = []

    def predict(root, release, frame, day, cutoff, *, on_v1, on_v2):
        assert (root, release, day, cutoff) == (tmp_path, v3, DAY, NOW)
        assert frame.race_id.unique().tolist() == [JUMP, MISSING_IDM]
        calls.append(frame.race_id.unique().tolist())
        on_v1(np.tile(uniform(), (2, 1)), proofs[0])
        on_v2(np.tile(stronger_first(), (2, 1)), proofs[1])
        return np.vstack((stronger_second(), stronger_first())), {
            **proofs[2], "fallback_fields": [MISSING_IDM],
        }

    stub_package(monkeypatch, "stable_obstacle_clock_release", predict=predict)
    result = publisher._publish_obstacle(DAY, rows, posts, declared, {}, NOW, NOW, lambda: NOW)
    return SimpleNamespace(rows=rows, posts=posts, declared=declared, immutable=immutable,
                           calls=calls, result=result, releases=(v1, v2, v3))


def test_clock_publisher_retains_both_immutable_parents(tmp_path, published_clock):
    result = published_clock.result
    assert result["model_version"] == forecast.OBSTACLE_CLOCK_MODEL
    assert result["races_written"] == 2 and result["incomplete_fields"] == [PARTIAL_FIELD]
    assert all(path.read_bytes() == previous for path, previous in published_clock.immutable.items())
    for model, release in zip((forecast.OBSTACLE_MODEL, forecast.OBSTACLE_IDM_MODEL,
                               forecast.OBSTACLE_CLOCK_MODEL), published_clock.releases, strict=True):
        item = read(tmp_path, MISSING_IDM, model)
        assert item["release_sha"] == release["release_sha"]
        assert item["track_code"] == forecast.OBSTACLE_TRACK_CODE
    old = read(tmp_path, MISSING_IDM, forecast.OBSTACLE_IDM_MODEL)
    new = read(tmp_path, MISSING_IDM, forecast.OBSTACLE_CLOCK_MODEL)
    assert old["horses"] == new["horses"]
    path = forecast.forecast_path(tmp_path, DAY, MISSING_IDM, model=forecast.OBSTACLE_CLOCK_MODEL)
    proof = common.sealed(common.read(path.parent / "inputs" / f"{new['input_sha']}.json"), "input_sha")
    assert proof["predictor"]["fallback_fields"] == [MISSING_IDM]
    assert not proof["target_market_prices_used"]

    complete = published_clock.rows.loc[~published_clock.rows.race_id.eq(PARTIAL_FIELD)]
    repeated = publisher._publish_obstacle(DAY, complete, published_clock.posts, published_clock.declared,
                                           {}, NOW, NOW, lambda: NOW)
    assert repeated["races_written"] == 0 and len(published_clock.calls) == 1


def test_obstacle_api_selects_v3_then_v2_and_prices_only_expected_return(monkeypatch, tmp_path, published_clock):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    rows = published_clock.rows
    frozen = SimpleNamespace(now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=frozen, UTC=dt.UTC))
    monkeypatch.setattr(api, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=POST))
    monkeypatch.setattr(api, "race_track_type", lambda *_: "障害")
    monkeypatch.setattr(api, "current_entry_keys", lambda _, rid: set(
        rows.loc[rows.race_id.eq(rid), ["horse_id", "horse_number"]].itertuples(index=False, name=None),
    ))

    def quote(_root, _race, field, *, now):
        return SimpleNamespace(prices=dict.fromkeys(field, SimpleNamespace(win=8, place_low=2, place_high=3)),
                               official_at=now, observed_at=now)

    monkeypatch.setattr(api, "latest_quote", quote)
    ready = api.stable_forecast(JUMP, None)
    assert ready.status == "ready" and ready.model_version == forecast.OBSTACLE_CLOCK_MODEL
    assert ready.horses[0].win_probability == stronger_second()[0, 0]
    assert ready.horses[0].win_expected_return == pytest.approx(stronger_second()[0, 0] * 8)
    assert ready.horses[0].place_expected_return_high == pytest.approx(stronger_second()[0, 2] * 3)

    forecast.obstacle_clock_activation_path(tmp_path).unlink()
    restored = api.stable_forecast(JUMP, None)
    assert restored.status == "ready" and restored.model_version == forecast.OBSTACLE_IDM_MODEL
    assert restored.horses[0].win_probability == stronger_first()[0, 0]
    assert all(path.read_bytes() == previous for path, previous in published_clock.immutable.items())
