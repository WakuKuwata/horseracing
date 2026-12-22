import datetime as dt
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as forecast, stable_slots as slots

from scripts import jrdb_archive200
from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common


DAY = dt.date(2026, 12, 5)
NOW = dt.datetime.combine(DAY, dt.time(8, 30), forecast.JST)
POST = dt.datetime.combine(DAY, dt.time(13), forecast.JST)
DIRT = "202605050101"
JUMP = "202605050102"
MISSING_IDM = "202605050103"
PARTIAL_FIELD = "202605050104"
BASELINE_SHA = "a" * 64
TURF_SHA = "b" * 64
SURFACE_SHA = "c" * 64
DISTANCE_SHA = "d" * 64
SEASON_SHA = "e" * 64
IDENTITY_SHA = "f" * 64
DRAW_SHA = "0" * 64


def activate(path, version, sha, *, effective=DAY, **fields):
    value = common.seal({
        "model_version": version, "release_sha": sha,
        "activated_at": (NOW - dt.timedelta(days=2)).isoformat(),
        "effective_date": effective.isoformat(), **fields,
    }, "active_sha")
    common.write(path, value)
    return value


def flat_parents(root):
    common.write(forecast.artifact_root(root) / "active.json", common.seal({
        "model_version": forecast.REFINED_MODEL, "release_sha": BASELINE_SHA,
        "activated_at": (NOW - dt.timedelta(days=3)).isoformat(),
    }, "active_sha"))
    effective = DAY - dt.timedelta(days=1)
    base = {"base_release_sha": BASELINE_SHA, "effective": effective}
    activate(forecast.turf_activation_path(root), forecast.TURF_MODEL, TURF_SHA, **base)
    activate(forecast.surface_activation_path(root), forecast.SURFACE_MODEL, SURFACE_SHA,
             turf_release_sha=TURF_SHA, **base)
    activate(forecast.distance_activation_path(root), forecast.DISTANCE_MODEL, DISTANCE_SHA,
             surface_release_sha=SURFACE_SHA, **base)
    activate(forecast.season_activation_path(root), forecast.SEASON_MODEL, SEASON_SHA,
             distance_release_sha=DISTANCE_SHA, **base)
    return activate(forecast.turf_identity_activation_path(root), forecast.TURF_IDENTITY_MODEL, IDENTITY_SHA,
                    season_release_sha=SEASON_SHA, **base)


def draw_activation(root, *, identity_sha=IDENTITY_SHA):
    return activate(forecast.dirt_draw_activation_path(root), forecast.DIRT_DRAW_MODEL, DRAW_SHA,
                    base_release_sha=BASELINE_SHA, turf_identity_release_sha=identity_sha)


def obstacle_manifests(root, *, idm_parent=None):
    base = common.seal({
        "model": forecast.OBSTACLE_MODEL, "model_year": DAY.year, "track_code": forecast.OBSTACLE_TRACK_CODE,
    }, "release_sha")
    upgraded = common.seal({
        "model": forecast.OBSTACLE_IDM_MODEL, "model_year": DAY.year, "track_code": forecast.OBSTACLE_TRACK_CODE,
        "base_release_sha": base["release_sha"],
    }, "release_sha")
    common.write(forecast.obstacle_release_path(root), base)
    common.write(forecast.obstacle_idm_release_path(root), upgraded)
    old = activate(forecast.obstacle_activation_path(root), forecast.OBSTACLE_MODEL, base["release_sha"],
                   effective=DAY - dt.timedelta(days=1), track_code=forecast.OBSTACLE_TRACK_CODE)
    new = activate(forecast.obstacle_idm_activation_path(root), forecast.OBSTACLE_IDM_MODEL, upgraded["release_sha"],
                   base_release_sha=idm_parent or base["release_sha"], track_code=forecast.OBSTACLE_TRACK_CODE)
    return base, upgraded, old, new


def roster(race_ids):
    return pd.DataFrame([
        {"race_date": DAY.isoformat(), "race_id": rid, "horse_id": f"202410{number:04d}",
         "horse_number": number, "track_code": track_code, "field_size": size}
        for rid, track_code, size, declared in race_ids for number in range(1, declared + 1)
    ])


def uniform(size=8):
    return np.tile(np.arange(1, 4) / size, (size, 1))


def stronger_first():
    values = uniform()
    values[:2, :] += [[.02], [-.02]]
    return values


def test_dirt_activation_respects_effective_day_and_parent_binding(tmp_path):
    identity = flat_parents(tmp_path)
    draw = draw_activation(tmp_path)
    assert forecast.release_for(tmp_path, DAY - dt.timedelta(days=1), now=NOW) == identity
    assert forecast.release_for(tmp_path, DAY, now=NOW) == draw

    draw_activation(tmp_path, identity_sha=TURF_SHA)
    with pytest.raises(ValueError, match="STABLE_DIRT_DRAW_PARENT_RELEASE_CHANGED"):
        forecast.release_for(tmp_path, DAY, now=NOW)
    forecast.dirt_draw_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, DAY, now=NOW) == identity


def test_obstacle_idm_activation_respects_effective_day_and_parent_binding(tmp_path):
    _, _, old, new = obstacle_manifests(tmp_path)
    assert forecast.obstacle_release_for(tmp_path, DAY - dt.timedelta(days=1), now=NOW) == old
    assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == new

    obstacle_manifests(tmp_path, idm_parent=DRAW_SHA)
    with pytest.raises(ValueError, match="STABLE_OBSTACLE_IDM_PARENT_RELEASE_CHANGED"):
        forecast.obstacle_release_for(tmp_path, DAY, now=NOW)
    forecast.obstacle_idm_activation_path(tmp_path).unlink()
    assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == old


def test_flat_publisher_stages_draw_after_identity_and_retains_parent(monkeypatch, tmp_path):
    identity = flat_parents(tmp_path)
    draw = draw_activation(tmp_path)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    other_dirt = "202605050107"
    turf_race = "202605050108"
    rows = roster([(DIRT, 2, 8, 8), (other_dirt, 2, 8, 8), (turf_race, 1, 8, 8)])
    rows["distance"] = rows.race_id.map({DIRT: 1600, other_dirt: 1801, turf_race: 1600})
    posts = dict.fromkeys(rows.race_id.unique(), POST)
    declared = dict.fromkeys(posts, 8)

    base_path = forecast.refined_release_path(tmp_path)
    spec = common.write(base_path.with_name("model-inputs.json"), {
        "categorical": publisher.rank.CATEGORICAL, "numeric": [], "temperatures": [1., 1., 1.],
    })
    model_file = base_path.with_name("model.txt")
    model_file.write_text("fixture")
    upstream = {"release_sha": TURF_SHA}
    base = {"model": forecast.REFINED_MODEL, "model_year": DAY.year, "release_sha": BASELINE_SHA,
            "history_release_sha": TURF_SHA, "files": {path.name: common.file_sha(path) for path in (spec, model_file)}}
    monkeypatch.setattr(publisher, "_sealed", lambda path, _: base if path == base_path else upstream)
    monkeypatch.setattr(publisher, "_history_with_form", lambda *_: (rows, [], BASELINE_SHA, None))
    monkeypatch.setattr(publisher.lgb, "Booster", lambda **_: SimpleNamespace(feature_name=lambda: publisher.rank.CATEGORICAL))
    monkeypatch.setattr(publisher, "_predict", lambda *_: np.tile(uniform(), (3, 1)))
    monkeypatch.setattr(publisher, "import_module", lambda *_args, **_kwargs: SimpleNamespace(pending=lambda *_: (None, set())))

    identity_values = np.tile(stronger_first(), (3, 1))

    def draw_mix(root, receipt, parent, frame, sizes, values, *, on_fallback):
        assert root == tmp_path and receipt == draw and parent == identity
        assert sizes.tolist() == [8, 8, 8]
        np.testing.assert_array_equal(values, identity_values)
        result = values.copy()
        middle = frame.track_code.eq(2) & frame.distance.between(1401, 1800)
        result[middle.to_numpy()] = uniform()
        on_fallback({})
        return result

    packages = {
        "stable_turf_release": lambda *args: args[-1],
        "stable_dirt_release": lambda *args, **_: (args[-3], []),
        "stable_dirt_distance_release": lambda *args: args[-1],
        "stable_dirt_season_release": lambda *args: args[-2],
        "stable_turf_identity_release": lambda *args: identity_values,
        "stable_dirt_draw_release": draw_mix,
    }
    for module, mix in packages.items():
        fake = SimpleNamespace(mix=mix)
        monkeypatch.setitem(sys.modules, f"scripts.jrdb_archive200.{module}", fake)
        monkeypatch.setattr(jrdb_archive200, module, fake, raising=False)

    result = publisher._publish_flat(DAY, rows, posts, declared, {}, NOW, NOW, lambda: NOW,
                                     stage_refined=False, runs=tmp_path)
    assert result["races_written"] == 3
    for rid in posts:
        parent = forecast.read_forecast(forecast.forecast_path(tmp_path, DAY, rid, model=forecast.TURF_IDENTITY_MODEL),
                                        DAY, rid, now=NOW)
        adopted = forecast.read_forecast(forecast.forecast_path(tmp_path, DAY, rid, model=forecast.DIRT_DRAW_MODEL),
                                         DAY, rid, now=NOW)
        assert parent["release_sha"] == IDENTITY_SHA and adopted["release_sha"] == DRAW_SHA
        assert (parent["horses"] == adopted["horses"]) is (rid != DIRT)


def test_dirt_rollback_keeps_issued_new_slot_and_restores_old_forecast(monkeypatch, tmp_path):
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    common.write(slots.activation_path(tmp_path), slots.seal({
        "schema_version": slots.SCHEMA, "activated_at": NOW.isoformat(),
    }, "activation_sha"))
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    rows = roster([(DIRT, 2, 8, 8)])
    for model, release, values in ((forecast.TURF_IDENTITY_MODEL, IDENTITY_SHA, uniform()),
                                   (forecast.DIRT_DRAW_MODEL, DRAW_SHA, stronger_first())):
        assert publisher._write_forecasts(DAY, rows, values, model, release, {DIRT}, {DIRT: POST},
                                          {DIRT: 8}, NOW, {}, [], BASELINE_SHA, lambda: NOW,
                                          dirt_cards=None) == 1

    official = POST - dt.timedelta(minutes=90)
    observed = official + dt.timedelta(seconds=25)
    quote = {
        "schema_version": "jra-official-win-place-snapshot-v1", "event_key": "dirt-fixture",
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
    assert issued["model_version"] == forecast.DIRT_DRAW_MODEL
    assert issued["rows"][0]["win_expected_return"] == pytest.approx(stronger_first()[0, 0] * 8)
    receipt = common.write(tmp_path / "dirt-fixture" / slots.DECISION, issued, immutable=True)

    forecast.dirt_draw_activation_path(tmp_path).unlink()
    archived = slots.read_decision(tmp_path, receipt, DAY, DIRT, 90, now=decided)
    assert archived == issued
    restored = slots.read_probability(tmp_path, DAY, DIRT, now=decided)
    assert restored["release_sha"] == IDENTITY_SHA
    assert restored["horses"][0]["win_probability"] == uniform()[0, 0]


@pytest.fixture
def published_obstacle(monkeypatch, tmp_path):
    base, upgraded, _, _ = obstacle_manifests(tmp_path)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    rows = roster([(JUMP, 3, 8, 8), (MISSING_IDM, 3, 8, 8), (PARTIAL_FIELD, 3, 8, 7)])
    posts = dict.fromkeys(rows.race_id.unique(), POST)
    declared = dict.fromkeys(posts, 8)
    base_proof = {"recent_formal_sed": [], "previous_runs_sha": BASELINE_SHA, "source_example": "v1"}
    assert publisher._write_obstacle_forecast(
        DAY, rows.loc[rows.race_id.eq(JUMP)], uniform(), base_proof, forecast.OBSTACLE_MODEL,
        base["release_sha"], {JUMP}, posts, declared, NOW, {}, lambda: NOW,
    ) == 1
    immutable = forecast.forecast_path(tmp_path, DAY, JUMP, model=forecast.OBSTACLE_MODEL)
    prior = immutable.read_bytes()
    calls = []

    def predict(root, release, frame, day, cutoff, *, on_base):
        assert (root, release, day, cutoff) == (tmp_path, upgraded, DAY, NOW)
        assert frame.race_id.unique().tolist() == [JUMP, MISSING_IDM]
        calls.append(frame.race_id.unique().tolist())
        original = np.vstack((uniform(), uniform()))
        on_base(original, base_proof)
        return np.vstack((stronger_first(), uniform())), {
            **base_proof, "source_example": "v2", "fallback_fields": [MISSING_IDM],
        }

    fake = SimpleNamespace(predict=predict)
    monkeypatch.setitem(sys.modules, "scripts.jrdb_archive200.stable_obstacle_idm_release", fake)
    monkeypatch.setattr(jrdb_archive200, "stable_obstacle_idm_release", fake, raising=False)
    result = publisher._publish_obstacle(DAY, rows, posts, declared, {}, NOW, NOW, lambda: NOW)
    return SimpleNamespace(rows=rows, posts=posts, declared=declared, immutable=immutable, prior=prior,
                           calls=calls, result=result)


def test_obstacle_idm_publisher_preserves_v1_and_marks_fallback(tmp_path, published_obstacle):
    result = published_obstacle.result
    assert result["model_version"] == forecast.OBSTACLE_IDM_MODEL
    assert result["races_written"] == 2 and result["incomplete_fields"] == [PARTIAL_FIELD]
    assert published_obstacle.immutable.read_bytes() == published_obstacle.prior
    rows = published_obstacle.rows
    repeated = publisher._publish_obstacle(DAY, rows.loc[~rows.race_id.eq(PARTIAL_FIELD)], published_obstacle.posts,
                                           published_obstacle.declared, {}, NOW, NOW, lambda: NOW)
    assert repeated["races_written"] == 0 and len(published_obstacle.calls) == 1

    missing_v1 = forecast.forecast_path(tmp_path, DAY, MISSING_IDM, model=forecast.OBSTACLE_MODEL)
    missing_v2 = forecast.forecast_path(tmp_path, DAY, MISSING_IDM, model=forecast.OBSTACLE_IDM_MODEL)
    old = forecast.read_forecast(missing_v1, DAY, MISSING_IDM, now=NOW)
    updated = forecast.read_forecast(missing_v2, DAY, MISSING_IDM, now=NOW)
    assert old["horses"] == updated["horses"]
    proof = common.sealed(common.read(missing_v2.parent / "inputs" / f"{updated['input_sha']}.json"), "input_sha")
    assert proof["predictor"]["fallback_fields"] == [MISSING_IDM]
    assert not proof["target_market_prices_used"]


def test_obstacle_idm_api_reads_both_versions_on_rollback(monkeypatch, tmp_path, published_obstacle):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    rows = published_obstacle.rows
    frozen_clock = SimpleNamespace(now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=frozen_clock, UTC=dt.UTC))
    monkeypatch.setattr(api, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=POST))
    monkeypatch.setattr(api, "race_track_type", lambda *_: "障害")
    monkeypatch.setattr(api, "latest_quote", lambda *_, **__: None)
    monkeypatch.setattr(api, "current_entry_keys", lambda _, rid: set(
        rows.loc[rows.race_id.eq(rid), ["horse_id", "horse_number"]].itertuples(index=False, name=None),
    ))
    ready = api.stable_forecast(JUMP, None)
    assert ready.status == "ready" and ready.model_version == forecast.OBSTACLE_IDM_MODEL
    assert ready.horses[0].win_probability == stronger_first()[0, 0]

    forecast.obstacle_idm_activation_path(tmp_path).unlink()
    restored = api.stable_forecast(JUMP, None)
    assert restored.status == "ready" and restored.model_version == forecast.OBSTACLE_MODEL
    assert restored.horses[0].win_probability == uniform()[0, 0]
    assert published_obstacle.immutable.read_bytes() == published_obstacle.prior
