import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast, stable_slots as slots

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests import test_jrdb_dirt_opponent_v12_routes as flat_routes
from scripts.tests import test_jrdb_obstacle_form_v4_routes as obstacle_routes
from scripts.tests.test_jrdb_adopted_draw_and_idm_routes import (
    BASELINE_SHA,
    DAY,
    DIRT,
    JUMP,
    NOW,
    PARTIAL_FIELD,
    POST,
    activate,
    draw_activation,
    flat_parents,
    obstacle_manifests,
    stronger_first,
    uniform,
)
from scripts.tests.test_jrdb_adopted_pace_clock_routes import (
    clock_activation,
    pace_activation,
    read,
    stronger_second,
    stub_package,
)
from scripts.tests.test_jrdb_dirt_opponent_v11_routes import DIRT_FALLBACK, _activate_opponent, _official_quote
from scripts.tests.test_jrdb_turf_clock_v10_routes import TURF, _activate_turf_clock

FLAT_SHA = "5" * 64
FLAT_FALLBACK = {DIRT_FALLBACK: "DIRT_RECENT_TEACHER_PARENT_FALLBACK"}
OBSTACLE_FALLBACK = {obstacle_routes.FORM_FALLBACK: "OBSTACLE_SUPPORT_HISTORY_UNAVAILABLE"}
published_v11 = flat_routes.published_v11
published_weight = flat_routes.published_weight
published_form = obstacle_routes.published_form


def _activate_flat(root, *, effective=DAY, parent_sha=flat_routes.WEIGHT_SHA):
    return activate(
        forecast.flat_recent_teacher_activation_path(root), forecast.FLAT_RECENT_TEACHER_MODEL,
        FLAT_SHA, effective=effective, base_release_sha=BASELINE_SHA, dirt_opponent_weight_release_sha=parent_sha,
    )


def _activate_obstacle(root, parents, *, effective=DAY, parent_sha=None):
    v1, v2, v3, v4 = parents
    release = common.seal({
        "model": forecast.OBSTACLE_SUPPORT_MODEL, "model_year": DAY.year,
        "track_code": forecast.OBSTACLE_TRACK_CODE, "base_release_sha": v1["release_sha"],
        "idm_release_sha": v2["release_sha"], "clock_release_sha": v3["release_sha"],
        "parent_release_sha": v4["release_sha"],
    }, "release_sha")
    common.write(forecast.obstacle_support_release_path(root), release)
    active = activate(
        forecast.obstacle_support_activation_path(root), forecast.OBSTACLE_SUPPORT_MODEL,
        release["release_sha"], effective=effective, track_code=forecast.OBSTACLE_TRACK_CODE,
        base_release_sha=v1["release_sha"], obstacle_form_release_sha=parent_sha or v4["release_sha"],
    )
    return release, active


def test_recent_teacher_effective_date_scope_and_exact_parent(tmp_path):
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    pace_activation(tmp_path)
    _activate_turf_clock(tmp_path)
    _activate_opponent(tmp_path)
    v12 = flat_routes._activate_weight(tmp_path)
    v1, v2, _, _ = obstacle_manifests(tmp_path)
    v3, _ = clock_activation(tmp_path, v1, v2)
    v4, obstacle_parent = obstacle_routes._activate_form(tmp_path, v1, v2, v3)
    parents = (v1, v2, v3, v4)
    following = DAY + dt.timedelta(days=1)

    flat = _activate_flat(tmp_path, effective=following)
    _, obstacle = _activate_obstacle(tmp_path, parents, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == v12
    assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == obstacle_parent
    assert forecast.release_for(tmp_path, following, now=NOW) == flat
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle

    _activate_flat(tmp_path, effective=following, parent_sha=BASELINE_SHA)
    with pytest.raises(ValueError, match="STABLE_FLAT_RECENT_TEACHER_PARENT_RELEASE_CHANGED"):
        forecast.release_for(tmp_path, following, now=NOW)
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle
    forecast.flat_recent_teacher_activation_path(tmp_path).unlink()
    _activate_obstacle(tmp_path, parents, effective=following, parent_sha=v3["release_sha"])
    with pytest.raises(ValueError, match="STABLE_OBSTACLE_SUPPORT_PARENT_RELEASE_CHANGED"):
        forecast.obstacle_release_for(tmp_path, following, now=NOW)
    assert forecast.release_for(tmp_path, following, now=NOW) == v12
    forecast.obstacle_support_activation_path(tmp_path).unlink()
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle_parent


def _snapshot_bytes(root, race, version):
    path = forecast.forecast_path(root, DAY, race, model=version)
    return {item: item.read_bytes() for item in path.parent.rglob("*.json")}


@pytest.fixture
def published_recent_flat(monkeypatch, tmp_path, published_weight):
    stored, v12, _ = published_weight
    active = _activate_flat(tmp_path)
    previous = {**stored.snapshots, **_snapshot_bytes(tmp_path, DIRT, forecast.DIRT_OPPONENT_WEIGHT_MODEL)}
    stored.calls.clear()

    def mix(root, receipt, parent, rows, sizes, incumbent, day, cutoff, *, form, history_receipts,
            parent_fallback, on_fallback, on_proof):
        assert (root, receipt, parent, day, cutoff) == (tmp_path, active, v12, DAY, NOW)
        assert rows.race_id.unique().tolist() == [DIRT, TURF, DIRT_FALLBACK]
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(incumbent, np.vstack((
            flat_routes._v12_dirt_probability(), stronger_second(), uniform(),
        )))
        assert parent_fallback[DIRT_FALLBACK] == flat_routes.WEIGHT_FALLBACK[DIRT_FALLBACK]
        out = incumbent.copy()
        out[rows.race_id.eq(DIRT).to_numpy()] = stronger_first()
        out[rows.race_id.eq(TURF).to_numpy()] = uniform()
        on_fallback(FLAT_FALLBACK)
        on_proof({"changed_fields": 2})
        stored.calls.append("v13")
        return out

    stub_package(monkeypatch, "stable_recent_teacher_flat_release", mix=mix)
    result = publisher._publish_flat(DAY, stored.rows, stored.posts, stored.declared, {}, NOW, NOW, lambda: NOW,
                                     stage_refined=False, runs=tmp_path)
    return SimpleNamespace(stored=stored, result=result, previous=previous)


def _proof(root, race, snapshot):
    path = forecast.forecast_path(root, DAY, race, model=snapshot["model_version"])
    return slots.read_sealed(path.parent / "inputs" / f"{snapshot['input_sha']}.json", "input_sha")


def test_flat_v13_only_pending_keeps_all_parent_snapshots(tmp_path, published_recent_flat):
    data = published_recent_flat
    assert data.result["races_written"] == 3
    assert data.stored.calls == ["v9", "v10", "v11", "v12", "v13"]
    assert all(path.read_bytes() == previous for path, previous in data.previous.items())
    for race, changed in ((DIRT, True), (TURF, True), (DIRT_FALLBACK, False)):
        parent = read(tmp_path, race, forecast.DIRT_OPPONENT_WEIGHT_MODEL)
        current = read(tmp_path, race, forecast.FLAT_RECENT_TEACHER_MODEL)
        assert current["release_sha"] == FLAT_SHA
        assert (current["horses"] != parent["horses"]) is changed
        proof = _proof(tmp_path, race, current)
        assert proof["target_market_prices_used"] is False
        assert proof["parent_release_sha"] == flat_routes.WEIGHT_SHA
        assert proof["recent_teacher_fallback"] == FLAT_FALLBACK
        assert proof["recent_teacher"] == {"changed_fields": 2}
    stored = data.stored
    again = publisher._publish_flat(DAY, stored.rows, stored.posts, stored.declared, {}, NOW, NOW, lambda: NOW,
                                    stage_refined=False, runs=tmp_path)
    assert again["races_written"] == 0 and stored.calls.count("v13") == 1


@pytest.fixture
def published_recent_obstacle(monkeypatch, tmp_path, published_form):
    data = published_form
    release, _ = _activate_obstacle(tmp_path, data.releases)
    previous = {path: content for parent in data.releases
                for path, content in _snapshot_bytes(tmp_path, JUMP, parent["model"]).items()}
    calls = []

    def predict(root, active, rows, day, cutoff, *, on_v1, on_v2, on_v3, on_v4):
        assert (root, active, day, cutoff) == (tmp_path, release, DAY, NOW)
        assert rows.race_id.unique().tolist() == [JUMP, obstacle_routes.FORM_FALLBACK]
        calls.append(active["release_sha"])
        proof = {"recent_formal_sed": [], "previous_runs_sha": BASELINE_SHA}
        parent_values = (
            np.tile(uniform(), (2, 1)), np.tile(stronger_first(), (2, 1)),
            np.tile(stronger_second(), (2, 1)), np.vstack((obstacle_routes._form_pick(), stronger_second())),
        )
        for callback, values in zip((on_v1, on_v2, on_v3, on_v4), parent_values, strict=True):
            callback(values, proof)
        return np.vstack((stronger_first(), stronger_second())), {**proof, "fallback_races": OBSTACLE_FALLBACK}

    stub_package(monkeypatch, "stable_recent_teacher_obstacle", predict=predict)
    result = publisher._publish_obstacle(DAY, data.rows, data.posts, data.declared, {}, NOW, NOW, lambda: NOW)
    return SimpleNamespace(stored=data, release=release, result=result, calls=calls, previous=previous)


def test_obstacle_v5_only_pending_keeps_parents_and_excludes_incomplete_field(tmp_path, published_recent_obstacle):
    data = published_recent_obstacle
    assert data.result["races_written"] == 2
    assert data.result["incomplete_fields"] == [PARTIAL_FIELD]
    assert all(path.read_bytes() == previous for path, previous in data.previous.items())
    for race, changed in ((JUMP, True), (obstacle_routes.FORM_FALLBACK, False)):
        parent = read(tmp_path, race, forecast.OBSTACLE_FORM_MODEL)
        current = read(tmp_path, race, forecast.OBSTACLE_SUPPORT_MODEL)
        assert current["release_sha"] == data.release["release_sha"]
        assert (current["horses"] != parent["horses"]) is changed
        proof = _proof(tmp_path, race, current)
        assert current["track_code"] == proof["track_code"] == forecast.OBSTACLE_TRACK_CODE
        assert proof["target_market_prices_used"] is False
        assert proof["predictor"]["fallback_races"] == OBSTACLE_FALLBACK
    assert not forecast.forecast_path(tmp_path, DAY, PARTIAL_FIELD, model=forecast.OBSTACLE_SUPPORT_MODEL).exists()
    stored = data.stored
    complete = stored.rows.loc[~stored.rows.race_id.eq(PARTIAL_FIELD)]
    again = publisher._publish_obstacle(DAY, complete, stored.posts, stored.declared, {}, NOW, NOW, lambda: NOW)
    assert again["races_written"] == 0 and data.calls == [data.release["release_sha"]]


@pytest.mark.parametrize("offset", (None, *slots.OFFSETS))
def test_flat_v13_all_slots_archive_after_rollback(offset, tmp_path, published_recent_flat):
    common.write(slots.activation_path(tmp_path), slots.seal({
        "schema_version": slots.SCHEMA, "activated_at": NOW.isoformat(),
    }, "activation_sha"))
    nominal = slots.nominal_time(DAY, POST, offset)
    observed = nominal + dt.timedelta(seconds=25)
    decided = observed + dt.timedelta(seconds=2)
    rows = published_recent_flat.stored.rows
    quote = _official_quote(rows.loc[rows.race_id.eq(DIRT)], offset, nominal, observed, "v13")
    decision = slots.build(tmp_path, DAY, DIRT, offset, quote, decided=decided)
    assert (decision["model_version"], decision["release_sha"]) == (forecast.FLAT_RECENT_TEACHER_MODEL, FLAT_SHA)
    for row, values in zip(decision["rows"], stronger_first(), strict=True):
        assert tuple(row[head] for head in forecast.PROBABILITIES) == pytest.approx(values)
        assert row["win_expected_return"] == pytest.approx(values[0] * 8)
        assert row["place_expected_return_low"] == pytest.approx(values[2] * 2)
        assert row["place_expected_return_high"] == pytest.approx(values[2] * 3)
    path = common.write(tmp_path / quote["event_key"] / slots.DECISION, decision, immutable=True)

    forecast.flat_recent_teacher_activation_path(tmp_path).unlink()
    parent = slots.read_probability(tmp_path, DAY, DIRT, now=decided, post=POST)
    assert parent["model_version"] == forecast.DIRT_OPPONENT_WEIGHT_MODEL
    assert slots.read_decision(tmp_path, path, DAY, DIRT, offset, now=decided) == decision


@pytest.mark.parametrize(("fixture", "race", "track", "model", "parent", "activation_path"), (
    ("published_recent_flat", DIRT, "ダート", forecast.FLAT_RECENT_TEACHER_MODEL,
     forecast.DIRT_OPPONENT_WEIGHT_MODEL, forecast.flat_recent_teacher_activation_path),
    ("published_recent_obstacle", JUMP, "障害", forecast.OBSTACLE_SUPPORT_MODEL,
     forecast.OBSTACLE_FORM_MODEL, forecast.obstacle_support_activation_path),
))
def test_live_api_probabilities_stay_fixed_as_official_odds_change(
    fixture, race, track, model, parent, activation_path, request, monkeypatch, tmp_path,
):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    data = request.getfixturevalue(fixture)
    rows = data.stored.rows
    field = set(rows.loc[rows.race_id.eq(race), ["horse_id", "horse_number"]].itertuples(index=False, name=None))
    frozen = SimpleNamespace(now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=frozen, UTC=dt.UTC))
    monkeypatch.setattr(api, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=POST, track_type=track))
    monkeypatch.setattr(api, "current_entry_keys", lambda *_: field)
    monkeypatch.setattr(api, "latest_quote", lambda *_args, **_kwargs: None)
    initial = api.stable_forecast(race, None)
    assert (initial.status, initial.model_version) == ("ready", model)
    assert initial.horses[0].win_expected_return is None

    for win, low, high in ((8, 2, 3), (12, 4, 5)):
        prices = dict.fromkeys(field, SimpleNamespace(win=win, place_low=low, place_high=high))
        quote = SimpleNamespace(prices=prices, official_at=NOW, observed_at=NOW)
        monkeypatch.setattr(api, "latest_quote", lambda *_args, quote=quote, **_kwargs: quote)
        updated = api.stable_forecast(race, None)
        assert updated.model_version == model and updated.odds_official_at == NOW
        for original, row in zip(initial.horses, updated.horses, strict=True):
            assert all(getattr(row, head) == getattr(original, head) for head in forecast.PROBABILITIES)
            assert row.win_expected_return == pytest.approx(row.win_probability * win)
            assert row.place_expected_return_low == pytest.approx(row.top3_probability * low)
            assert row.place_expected_return_high == pytest.approx(row.top3_probability * high)

    activation_path(tmp_path).unlink()
    restored = api.stable_forecast(race, None)
    assert (restored.status, restored.model_version) == ("ready", parent)
    assert restored.horses[0].win_probability != initial.horses[0].win_probability
