import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast
from horseracing_eval import stable_slots as slots

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests.test_jrdb_adopted_draw_and_idm_routes import (
    BASELINE_SHA,
    DAY,
    DIRT,
    NOW,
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
from scripts.tests.test_jrdb_adopted_pace_clock_routes import (
    PACE_SHA,
    clock_activation,
    pace_activation,
    read,
    stronger_second,
    stub_package,
)
from scripts.tests.test_jrdb_turf_clock_v10_routes import (
    CLOCK_SHA,
    TURF,
    _activate_turf_clock,
)

DIRT_FALLBACK = "202605050110"
OPPONENT_SHA = "3" * 64


def _activate_opponent(root, *, effective=DAY, parent_sha=CLOCK_SHA, base_sha=BASELINE_SHA):
    return activate(forecast.dirt_opponent_activation_path(root), forecast.DIRT_OPPONENT_MODEL, OPPONENT_SHA,
                    effective=effective, base_release_sha=base_sha, turf_clock_release_sha=parent_sha)


def test_dirt_opponent_selects_effective_date_and_requires_exact_v10_parent(tmp_path):
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    pace_activation(tmp_path)
    v10 = _activate_turf_clock(tmp_path)
    old_obstacle, idm, _, _ = obstacle_manifests(tmp_path)
    _, obstacle = clock_activation(tmp_path, old_obstacle, idm)
    following = DAY + dt.timedelta(days=1)
    v11 = _activate_opponent(tmp_path, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == v10
    assert forecast.release_for(tmp_path, following, now=NOW) == v11
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle
    assert forecast.dirt_opponent_release_path(tmp_path).parent.name == forecast.DIRT_OPPONENT_MODEL

    for mismatched in ({"parent_sha": PACE_SHA}, {"base_sha": TURF_SHA}):
        _activate_opponent(tmp_path, effective=following, **mismatched)
        assert forecast.release_for(tmp_path, DAY, now=NOW) == v10
        with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
            forecast.release_for(tmp_path, following, now=NOW)

    _activate_opponent(tmp_path, effective=following)
    forecast.turf_clock_activation_path(tmp_path).unlink()
    with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
        forecast.release_for(tmp_path, following, now=NOW)

    _activate_turf_clock(tmp_path)
    forecast.dirt_opponent_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, following, now=NOW) == v10


@pytest.fixture
def published_dirt_opponent(monkeypatch, tmp_path):
    flat_parents(tmp_path)
    draw = draw_activation(tmp_path)
    pace = pace_activation(tmp_path)
    v10 = _activate_turf_clock(tmp_path)
    v11 = _activate_opponent(tmp_path)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    rows = roster([(DIRT, 2, 8, 8), (TURF, 1, 8, 8), (DIRT_FALLBACK, 2, 8, 8)])
    rows["distance"] = rows.race_id.map({DIRT: 1600, TURF: 2200, DIRT_FALLBACK: 1200})
    posts = dict.fromkeys(rows.race_id.unique(), POST)
    declared = dict.fromkeys(posts, 8)
    v9_prob = np.vstack((stronger_first(), uniform(), uniform()))
    v10_prob = np.vstack((stronger_first(), stronger_second(), uniform()))
    versions = (forecast.REFINED_MODEL, forecast.TURF_MODEL, forecast.SURFACE_MODEL,
                forecast.DISTANCE_MODEL, forecast.SEASON_MODEL, forecast.TURF_IDENTITY_MODEL,
                forecast.DIRT_DRAW_MODEL, forecast.DIRT_PACE_MODEL, forecast.TURF_CLOCK_MODEL)
    snapshots = {}
    for version in versions:
        sha = {forecast.DIRT_PACE_MODEL: PACE_SHA, forecast.TURF_CLOCK_MODEL: CLOCK_SHA}.get(version, BASELINE_SHA)
        values = v10_prob if version == forecast.TURF_CLOCK_MODEL else v9_prob
        assert publisher._write_forecasts(DAY, rows, values, version, sha, set(posts), posts, declared,
                                          NOW, {}, [], BASELINE_SHA, lambda: NOW, dirt_cards=None) == 3
        for rid in posts:
            path = forecast.forecast_path(tmp_path, DAY, rid, model=version)
            snapshots[path] = path.read_bytes()

    base_path = forecast.refined_release_path(tmp_path)
    spec = common.write(base_path.with_name("model-inputs.json"), {
        "categorical": publisher.rank.CATEGORICAL, "numeric": [], "temperatures": [1., 1., 1.],
    })
    model = base_path.with_name("model.txt")
    model.write_text("fixture")
    base = {"model": forecast.REFINED_MODEL, "model_year": DAY.year, "release_sha": BASELINE_SHA,
            "history_release_sha": TURF_SHA, "files": {p.name: common.file_sha(p) for p in (spec, model)}}
    history = object()
    monkeypatch.setattr(publisher, "_sealed", lambda path, _: base if path == base_path else {"release_sha": TURF_SHA})
    monkeypatch.setattr(publisher, "_history_with_form", lambda *args: (args[2], [], BASELINE_SHA, history))
    monkeypatch.setattr(publisher.lgb, "Booster", lambda **_: SimpleNamespace(feature_name=lambda: publisher.rank.CATEGORICAL))
    monkeypatch.setattr(publisher, "_predict", lambda *_: np.tile(uniform(), (3, 1)))
    monkeypatch.setattr(publisher, "import_module", lambda *_args, **_kwargs: SimpleNamespace(pending=lambda *_: (None, set())))
    calls = []

    def dirt_pace(root, receipt, parent, frame, sizes, incumbent, *, on_fallback):
        assert (root, receipt, parent) == (tmp_path, pace, draw)
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(incumbent, np.tile(uniform(), (3, 1)))
        on_fallback({})
        calls.append("v9")
        return v9_prob.copy()

    def turf_clock(root, receipt, parent, frame, sizes, incumbent, day, cutoff, *, form, on_fallback, on_proof):
        assert (root, receipt, parent, day, cutoff, form) == (tmp_path, v10, pace, DAY, NOW, history)
        np.testing.assert_array_equal(incumbent, v9_prob)
        on_fallback({})
        on_proof({"release_data_sha": TURF_SHA})
        calls.append("v10")
        return v10_prob.copy()

    def dirt_opponent(root, receipt, parent, frame, sizes, incumbent, day, cutoff, *, form, on_fallback, on_proof):
        assert (root, receipt, parent, day, cutoff, form) == (tmp_path, v11, v10, DAY, NOW, history)
        assert frame.race_id.unique().tolist() == [DIRT, TURF, DIRT_FALLBACK]
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(incumbent, v10_prob)
        on_fallback({DIRT_FALLBACK: "DIRT_OPPONENT_HISTORY_UNAVAILABLE"})
        on_proof({"release_data_sha": TURF_SHA})
        output = incumbent.copy()
        output[frame.race_id.eq(DIRT).to_numpy()] = stronger_second()
        calls.append("v11")
        return output

    for name, mix in {
        "stable_turf_release": lambda *args: args[-1],
        "stable_dirt_release": lambda *args, **_: (args[-3], []),
        "stable_dirt_distance_release": lambda *args: args[-1],
        "stable_dirt_season_release": lambda *args: args[-2],
        "stable_turf_identity_release": lambda *args: args[-1],
        "stable_dirt_draw_release": lambda *args, **_: args[-1],
        "stable_dirt_pace_release": dirt_pace,
        "stable_turf_clock_release": turf_clock,
        "stable_dirt_opponent_release": dirt_opponent,
    }.items():
        stub_package(monkeypatch, name, mix=mix)

    result = publisher._publish_flat(DAY, rows, posts, declared, {}, NOW, NOW, lambda: NOW,
                                     stage_refined=False, runs=tmp_path)
    return SimpleNamespace(rows=rows, posts=posts, declared=declared, snapshots=snapshots,
                           result=result, calls=calls, v11=v11)


def test_dirt_opponent_publishes_all_flat_fields_and_preserves_parent_snapshots(tmp_path, published_dirt_opponent):
    saved = published_dirt_opponent
    assert saved.result["races_written"] == 3 and saved.calls == ["v9", "v10", "v11"]
    assert all(path.read_bytes() == original for path, original in saved.snapshots.items())
    for rid in saved.posts:
        previous, updated = (read(tmp_path, rid, model) for model in (forecast.TURF_CLOCK_MODEL, forecast.DIRT_OPPONENT_MODEL))
        assert (previous["release_sha"], updated["release_sha"]) == (CLOCK_SHA, OPPONENT_SHA)
        assert (previous["horses"] == updated["horses"]) is (rid != DIRT)
    path = forecast.forecast_path(tmp_path, DAY, DIRT_FALLBACK, model=forecast.DIRT_OPPONENT_MODEL)
    value = read(tmp_path, DIRT_FALLBACK, forecast.DIRT_OPPONENT_MODEL)
    proof = slots.read_sealed(path.parent / "inputs" / f"{value['input_sha']}.json", "input_sha")
    assert proof["target_market_prices_used"] is False and proof["parent_release_sha"] == CLOCK_SHA
    assert proof["dirt_opponent_fallback"] == {DIRT_FALLBACK: "DIRT_OPPONENT_HISTORY_UNAVAILABLE"}
    assert proof["dirt_opponent"] == {"release_data_sha": TURF_SHA}

    repeated = publisher._publish_flat(DAY, saved.rows, saved.posts, saved.declared, {}, NOW, NOW, lambda: NOW,
                                       stage_refined=False, runs=tmp_path)
    assert repeated["races_written"] == 0 and saved.calls == ["v9", "v10", "v11"]


def _official_quote(field, offset, nominal, observed, event):
    return {
        "schema_version": "jra-official-win-place-snapshot-v1", "event_key": event,
        "nominal_offset_minutes": offset, "kind": "win_place_odds", "source": "jra_official",
        "source_contract_version": slots.source.VERSION, "source_contract_sha": slots.source.CONTRACT_SHA,
        "race_id": DIRT, "race_date": DAY.isoformat(), "official_at": nominal.isoformat(),
        "observed_at": observed.isoformat(), "scheduled_post_at": POST.isoformat(),
        "rows": [{"horse_id": row.horse_id, "horse_number": row.horse_number,
                  "values": {"entry_status": "started", "win_odds": 8, "place_low": 2, "place_high": 3}}
                 for row in field.itertuples()],
    }


@pytest.mark.parametrize("offset", (None, *slots.OFFSETS))
def test_v11_time_slots_and_both_generations_of_receipts_survive_rollback(offset, tmp_path, published_dirt_opponent):
    common.write(slots.activation_path(tmp_path), slots.seal({
        "schema_version": slots.SCHEMA, "activated_at": NOW.isoformat(),
    }, "activation_sha"))
    nominal = slots.nominal_time(DAY, POST, offset)
    observed = nominal + dt.timedelta(seconds=25)
    decided = observed + dt.timedelta(seconds=2)
    rows = published_dirt_opponent.rows
    field = rows.loc[rows.race_id.eq(DIRT)]
    active = forecast.dirt_opponent_activation_path(tmp_path)
    archived = []
    active.unlink()
    for model, sha, event, probability in (
        (forecast.TURF_CLOCK_MODEL, CLOCK_SHA, "pre-v11", stronger_first()),
        (forecast.DIRT_OPPONENT_MODEL, OPPONENT_SHA, "v11", stronger_second()),
    ):
        if model == forecast.DIRT_OPPONENT_MODEL:
            common.write(active, published_dirt_opponent.v11)
        quote = _official_quote(field, offset, nominal, observed, event)
        decision = slots.build(tmp_path, DAY, DIRT, offset, quote, decided=decided)
        assert decision["model_version"] == model and decision["release_sha"] == sha
        assert decision["rows"][0]["win_expected_return"] == pytest.approx(probability[0, 0] * 8)
        assert decision["rows"][0]["place_expected_return_high"] == pytest.approx(probability[0, 2] * 3)
        path = common.write(tmp_path / event / slots.DECISION, decision, immutable=True)
        archived.append((path, decision))

    for path, decision in archived:
        assert slots.read_decision(tmp_path, path, DAY, DIRT, offset, now=decided) == decision
    active.unlink()
    assert slots.read_probability(tmp_path, DAY, DIRT, now=decided, post=POST)["release_sha"] == CLOCK_SHA
    for path, decision in archived:
        assert slots.read_decision(tmp_path, path, DAY, DIRT, offset, now=decided) == decision


def test_flat_api_serves_v11_and_prices_change_expected_return_only(monkeypatch, tmp_path, published_dirt_opponent):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    frozen = SimpleNamespace(now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=frozen, UTC=dt.UTC))
    monkeypatch.setattr(api, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=POST))
    monkeypatch.setattr(api, "race_track_type", lambda _, rid: "芝" if rid == TURF else "ダート")
    monkeypatch.setattr(api, "current_entry_keys", lambda _, rid: set(
        published_dirt_opponent.rows.loc[published_dirt_opponent.rows.race_id.eq(rid), ["horse_id", "horse_number"]]
        .itertuples(index=False, name=None),
    ))
    monkeypatch.setattr(api, "latest_quote", lambda *_args, **_kwargs: None)
    unpriced, turf, fallback = (api.stable_forecast(rid, None) for rid in (DIRT, TURF, DIRT_FALLBACK))
    assert all(result.status == "ready" and result.model_version == forecast.DIRT_OPPONENT_MODEL
               for result in (unpriced, turf, fallback))
    assert unpriced.horses[0].win_probability == stronger_second()[0, 0]
    assert turf.horses[1].win_probability == stronger_second()[1, 0]
    assert fallback.horses[0].win_probability == uniform()[0, 0]

    def quote(_root, _race, field, *, now):
        return SimpleNamespace(prices=dict.fromkeys(field, SimpleNamespace(win=8, place_low=2, place_high=3)),
                               official_at=now, observed_at=now)

    monkeypatch.setattr(api, "latest_quote", quote)
    priced = api.stable_forecast(DIRT, None)
    for old, current in zip(unpriced.horses, priced.horses, strict=True):
        for label in forecast.PROBABILITIES:
            assert getattr(old, label) == getattr(current, label)
        assert old.win_expected_return is None
        assert current.win_expected_return == pytest.approx(current.win_probability * 8)
        assert current.place_expected_return_low == pytest.approx(current.top3_probability * 2)
        assert current.place_expected_return_high == pytest.approx(current.top3_probability * 3)

    forecast.dirt_opponent_activation_path(tmp_path).unlink()
    restored = api.stable_forecast(DIRT, None)
    assert restored.status == "ready" and restored.model_version == forecast.TURF_CLOCK_MODEL
    assert restored.horses[0].win_probability == stronger_first()[0, 0]
