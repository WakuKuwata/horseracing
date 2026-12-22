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

TURF = "202605050108"
TURF_FALLBACK = "202605050109"
CLOCK_SHA = "2" * 64


def _activate_turf_clock(root, *, effective=DAY, parent_sha=PACE_SHA, base_sha=BASELINE_SHA):
    return activate(forecast.turf_clock_activation_path(root), forecast.TURF_CLOCK_MODEL, CLOCK_SHA,
                    effective=effective, base_release_sha=base_sha, dirt_pace_release_sha=parent_sha)


def test_turf_clock_activation_binds_to_v9_without_changing_obstacle_routing(tmp_path):
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    pace = pace_activation(tmp_path)
    v1, v2, _, _ = obstacle_manifests(tmp_path)
    _, obstacle = clock_activation(tmp_path, v1, v2)
    following = DAY + dt.timedelta(days=1)
    clock = _activate_turf_clock(tmp_path, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == pace
    assert forecast.release_for(tmp_path, following, now=NOW) == clock
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle
    assert forecast.turf_clock_release_path(tmp_path).parent.name == forecast.TURF_CLOCK_MODEL

    for incorrect in ({"parent_sha": TURF_SHA}, {"base_sha": TURF_SHA}):
        _activate_turf_clock(tmp_path, effective=following, **incorrect)
        assert forecast.release_for(tmp_path, DAY, now=NOW) == pace
        with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
            forecast.release_for(tmp_path, following, now=NOW)

    forecast.turf_clock_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, following, now=NOW) == pace


@pytest.fixture
def published_turf_clock(monkeypatch, tmp_path):
    flat_parents(tmp_path)
    draw = draw_activation(tmp_path)
    pace = pace_activation(tmp_path)
    clock = _activate_turf_clock(tmp_path)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    rows = roster([(DIRT, 2, 8, 8), (TURF, 1, 8, 8), (TURF_FALLBACK, 1, 8, 8)])
    rows["distance"] = rows.race_id.map({DIRT: 1600, TURF: 2200, TURF_FALLBACK: 1200})
    posts, declared = dict.fromkeys(rows.race_id.unique(), POST), dict.fromkeys(rows.race_id.unique(), 8)
    v9_values = np.vstack((stronger_first(), uniform(), stronger_first()))
    versions = (forecast.REFINED_MODEL, forecast.TURF_MODEL, forecast.SURFACE_MODEL,
                forecast.DISTANCE_MODEL, forecast.SEASON_MODEL, forecast.TURF_IDENTITY_MODEL,
                forecast.DIRT_DRAW_MODEL, forecast.DIRT_PACE_MODEL)
    snapshots = {}
    for version in versions:
        sha = PACE_SHA if version == forecast.DIRT_PACE_MODEL else BASELINE_SHA
        assert publisher._write_forecasts(DAY, rows, v9_values, version, sha, set(posts), posts, declared,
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
    monkeypatch.setattr(publisher, "_sealed", lambda path, _: base if path == base_path else {"release_sha": TURF_SHA})
    monkeypatch.setattr(publisher, "_history_with_form", lambda *args: (args[2], [], BASELINE_SHA, None))
    monkeypatch.setattr(publisher.lgb, "Booster", lambda **_: SimpleNamespace(feature_name=lambda: publisher.rank.CATEGORICAL))
    monkeypatch.setattr(publisher, "_predict", lambda *_: np.tile(uniform(), (3, 1)))
    monkeypatch.setattr(publisher, "import_module", lambda *_args, **_kwargs: SimpleNamespace(pending=lambda *_: (None, set())))
    calls = []

    def current_pace(root, receipt, parent, frame, sizes, incumbent, *, on_fallback):
        assert (root, receipt, parent) == (tmp_path, pace, draw)
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(incumbent, np.tile(uniform(), (3, 1)))
        on_fallback({})
        calls.append("v9")
        return v9_values.copy()

    def turf_clock(root, receipt, parent, frame, sizes, incumbent, day, cutoff, *, on_fallback, on_proof, form):
        assert (root, receipt, parent, day, cutoff) == (tmp_path, clock, pace, DAY, NOW)
        assert form is None
        assert frame.race_id.unique().tolist() == [DIRT, TURF, TURF_FALLBACK]
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(incumbent, v9_values)
        on_fallback({TURF_FALLBACK: "STABLE_TURF_CLOCK_CARD_INVALID"})
        on_proof({"release_data_sha": TURF_SHA})
        result = incumbent.copy()
        result[frame.race_id.eq(TURF).to_numpy()] = stronger_second()
        calls.append("v10")
        return result

    for name, mix in {
        "stable_turf_release": lambda *args: args[-1],
        "stable_dirt_release": lambda *args, **_: (args[-3], []),
        "stable_dirt_distance_release": lambda *args: args[-1],
        "stable_dirt_season_release": lambda *args: args[-2],
        "stable_turf_identity_release": lambda *args: args[-1],
        "stable_dirt_draw_release": lambda *args, **_: args[-1],
        "stable_dirt_pace_release": current_pace,
        "stable_turf_clock_release": turf_clock,
    }.items():
        stub_package(monkeypatch, name, mix=mix)

    result = publisher._publish_flat(DAY, rows, posts, declared, {}, NOW, NOW, lambda: NOW,
                                     stage_refined=False, runs=tmp_path)
    return SimpleNamespace(rows=rows, posts=posts, declared=declared, snapshots=snapshots,
                           result=result, calls=calls, clock=clock)


def test_turf_clock_publishes_when_only_v10_is_pending_and_preserves_v9(tmp_path, published_turf_clock):
    saved = published_turf_clock
    assert saved.result["races_written"] == 3 and saved.calls == ["v9", "v10"]
    assert all(path.read_bytes() == original for path, original in saved.snapshots.items())
    for rid in saved.posts:
        previous, updated = (read(tmp_path, rid, model) for model in (forecast.DIRT_PACE_MODEL, forecast.TURF_CLOCK_MODEL))
        assert (previous["release_sha"], updated["release_sha"]) == (PACE_SHA, CLOCK_SHA)
        assert (previous["horses"] == updated["horses"]) is (rid != TURF)
    path = forecast.forecast_path(tmp_path, DAY, TURF_FALLBACK, model=forecast.TURF_CLOCK_MODEL)
    value = read(tmp_path, TURF_FALLBACK, forecast.TURF_CLOCK_MODEL)
    proof = slots.read_sealed(path.parent / "inputs" / f"{value['input_sha']}.json", "input_sha")
    assert proof["target_market_prices_used"] is False and proof["parent_release_sha"] == PACE_SHA
    assert proof["turf_clock_fallback"] == {TURF_FALLBACK: "STABLE_TURF_CLOCK_CARD_INVALID"}
    assert proof["turf_clock"] == {"release_data_sha": TURF_SHA}

    repeated = publisher._publish_flat(DAY, saved.rows, saved.posts, saved.declared, {}, NOW, NOW, lambda: NOW,
                                       stage_refined=False, runs=tmp_path)
    assert repeated["races_written"] == 0 and saved.calls == ["v9", "v10"]


@pytest.mark.parametrize("offset", (None, *slots.OFFSETS))
def test_time_slots_use_v10_and_both_generations_of_receipts_survive_rollback(offset, tmp_path, published_turf_clock):
    common.write(slots.activation_path(tmp_path), slots.seal({
        "schema_version": slots.SCHEMA, "activated_at": NOW.isoformat(),
    }, "activation_sha"))
    nominal = slots.nominal_time(DAY, POST, offset)
    observed = nominal + dt.timedelta(seconds=25)
    decided = observed + dt.timedelta(seconds=2)
    field = published_turf_clock.rows.loc[published_turf_clock.rows.race_id.eq(TURF)]
    activation = forecast.turf_clock_activation_path(tmp_path)
    archived = []
    for model, sha, event, prob in (
        (forecast.DIRT_PACE_MODEL, PACE_SHA, "pre-v10", uniform()),
        (forecast.TURF_CLOCK_MODEL, CLOCK_SHA, "v10", stronger_second()),
    ):
        if model == forecast.DIRT_PACE_MODEL:
            activation.unlink()
        else:
            common.write(activation, published_turf_clock.clock)
        quote = {
            "schema_version": "jra-official-win-place-snapshot-v1", "event_key": event,
            "nominal_offset_minutes": offset, "kind": "win_place_odds", "source": "jra_official",
            "source_contract_version": slots.source.VERSION, "source_contract_sha": slots.source.CONTRACT_SHA,
            "race_id": TURF, "race_date": DAY.isoformat(), "official_at": nominal.isoformat(),
            "observed_at": observed.isoformat(), "scheduled_post_at": POST.isoformat(),
            "rows": [{"horse_id": row.horse_id, "horse_number": row.horse_number,
                      "values": {"entry_status": "started", "win_odds": 8, "place_low": 2, "place_high": 3}}
                     for row in field.itertuples()],
        }
        decision = slots.build(tmp_path, DAY, TURF, offset, quote, decided=decided)
        assert decision["model_version"] == model and decision["release_sha"] == sha
        assert decision["rows"][0]["win_expected_return"] == pytest.approx(prob[0, 0] * 8)
        assert decision["rows"][0]["place_expected_return_high"] == pytest.approx(prob[0, 2] * 3)
        path = common.write(tmp_path / event / slots.DECISION, decision, immutable=True)
        archived.append((path, decision))

    for path, decision in archived:
        assert slots.read_decision(tmp_path, path, DAY, TURF, offset, now=decided) == decision
    activation.unlink()
    assert slots.read_probability(tmp_path, DAY, TURF, now=decided, post=POST)["release_sha"] == PACE_SHA
    for path, decision in archived:
        assert slots.read_decision(tmp_path, path, DAY, TURF, offset, now=decided) == decision


def test_flat_api_uses_v10_probabilities_and_official_odds_only_for_return(monkeypatch, tmp_path, published_turf_clock):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    frozen = SimpleNamespace(now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=frozen, UTC=dt.UTC))
    monkeypatch.setattr(api, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=POST))
    monkeypatch.setattr(api, "race_track_type", lambda _, rid: "ダート" if rid == DIRT else "芝")
    monkeypatch.setattr(api, "current_entry_keys", lambda _, rid: set(
        published_turf_clock.rows.loc[published_turf_clock.rows.race_id.eq(rid), ["horse_id", "horse_number"]]
        .itertuples(index=False, name=None),
    ))
    monkeypatch.setattr(api, "latest_quote", lambda *_args, **_kwargs: None)
    unpriced = api.stable_forecast(TURF, None)
    dirt = api.stable_forecast(DIRT, None)
    assert unpriced.status == dirt.status == "ready"
    assert unpriced.model_version == dirt.model_version == forecast.TURF_CLOCK_MODEL
    assert unpriced.horses[0].win_probability == stronger_second()[0, 0]
    assert dirt.horses[0].win_probability == stronger_first()[0, 0]

    def quote(_root, _race, field, *, now):
        return SimpleNamespace(prices=dict.fromkeys(field, SimpleNamespace(win=8, place_low=2, place_high=3)),
                               official_at=now, observed_at=now)

    monkeypatch.setattr(api, "latest_quote", quote)
    priced = api.stable_forecast(TURF, None)
    for previous, current in zip(unpriced.horses, priced.horses, strict=True):
        for head in forecast.PROBABILITIES:
            assert getattr(previous, head) == getattr(current, head)
        assert previous.win_expected_return is None
        assert current.win_expected_return == pytest.approx(current.win_probability * 8)
        assert current.place_expected_return_low == pytest.approx(current.top3_probability * 2)
        assert current.place_expected_return_high == pytest.approx(current.top3_probability * 3)

    forecast.turf_clock_activation_path(tmp_path).unlink()
    restored = api.stable_forecast(TURF, None)
    assert restored.status == "ready" and restored.model_version == forecast.DIRT_PACE_MODEL
    assert restored.horses[0].win_probability == uniform()[0, 0]
