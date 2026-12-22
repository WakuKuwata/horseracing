import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast
from horseracing_eval import stable_slots as slots

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests import test_jrdb_dirt_opponent_v11_routes as v11_routes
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
from scripts.tests.test_jrdb_dirt_opponent_v11_routes import (
    DIRT_FALLBACK,
    OPPONENT_SHA,
    _activate_opponent,
    _official_quote,
)
from scripts.tests.test_jrdb_turf_clock_v10_routes import (
    CLOCK_SHA,
    TURF,
    _activate_turf_clock,
)

WEIGHT_SHA = "4" * 64
PARENT_FALLBACK = {DIRT_FALLBACK: "DIRT_OPPONENT_HISTORY_UNAVAILABLE"}
WEIGHT_FALLBACK = {DIRT_FALLBACK: "DIRT_OPPONENT_WEIGHT_PARENT_FALLBACK"}
published_v11 = v11_routes.published_dirt_opponent


def _activate_weight(root, *, effective=DAY, parent_sha=OPPONENT_SHA, base_sha=BASELINE_SHA):
    return activate(forecast.dirt_opponent_weight_activation_path(root), forecast.DIRT_OPPONENT_WEIGHT_MODEL,
                    WEIGHT_SHA, effective=effective, base_release_sha=base_sha,
                    dirt_opponent_release_sha=parent_sha)


def _v12_dirt_probability():
    base = stronger_first()
    return base + (0.95 / 0.65) * (stronger_second() - base)


def test_weight_effective_date_exact_parent_and_obstacle_scope(tmp_path):
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    pace_activation(tmp_path)
    _activate_turf_clock(tmp_path)
    v11 = _activate_opponent(tmp_path)
    old_obstacle, idm, _, _ = obstacle_manifests(tmp_path)
    _, obstacle = clock_activation(tmp_path, old_obstacle, idm)
    following = DAY + dt.timedelta(days=1)
    v12 = _activate_weight(tmp_path, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == v11
    assert forecast.release_for(tmp_path, following, now=NOW) == v12
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle
    assert forecast.dirt_opponent_weight_release_path(tmp_path).parent.name == forecast.DIRT_OPPONENT_WEIGHT_MODEL

    for wrong in ({"parent_sha": CLOCK_SHA}, {"base_sha": TURF_SHA}):
        _activate_weight(tmp_path, effective=following, **wrong)
        assert forecast.release_for(tmp_path, DAY, now=NOW) == v11
        with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
            forecast.release_for(tmp_path, following, now=NOW)

    _activate_weight(tmp_path, effective=following)
    forecast.dirt_opponent_activation_path(tmp_path).unlink()
    with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
        forecast.release_for(tmp_path, following, now=NOW)

    _activate_opponent(tmp_path)
    forecast.dirt_opponent_weight_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, following, now=NOW) == v11


@pytest.fixture
def published_weight(monkeypatch, tmp_path, published_v11):
    stored = published_v11
    v12 = _activate_weight(tmp_path)
    earlier = forecast.forecast_path(tmp_path, DAY, DIRT, model=forecast.DIRT_OPPONENT_MODEL).parent
    stored.snapshots.update({path: path.read_bytes() for path in earlier.rglob("*.json")})
    stored.calls.clear()

    def weight(root, receipt, parent, rows, sizes, before, incumbent, *, parent_fallback, on_fallback, on_proof):
        assert (root, receipt, parent) == (tmp_path, v12, stored.v11)
        assert rows.race_id.unique().tolist() == [DIRT, TURF, DIRT_FALLBACK]
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(before, np.vstack((stronger_first(), stronger_second(), uniform())))
        np.testing.assert_array_equal(incumbent, np.vstack((stronger_second(), stronger_second(), uniform())))
        assert parent_fallback == PARENT_FALLBACK
        out = incumbent.copy()
        out[rows.race_id.eq(DIRT).to_numpy()] = _v12_dirt_probability()
        on_fallback(WEIGHT_FALLBACK)
        on_proof({"share": 0.95})
        stored.calls.append("v12")
        return out

    stub_package(monkeypatch, "stable_dirt_opponent_weight_release", mix=weight)
    result = publisher._publish_flat(DAY, stored.rows, stored.posts, stored.declared, {}, NOW, NOW, lambda: NOW,
                                     stage_refined=False, runs=tmp_path)
    return stored, v12, result


def test_weight_publisher_with_only_v12_pending_keeps_existing_snapshots(tmp_path, published_weight):
    stored, _, result = published_weight
    assert result["races_written"] == 3 and stored.calls == ["v9", "v10", "v11", "v12"]
    assert all(path.read_bytes() == original for path, original in stored.snapshots.items())
    for rid in stored.posts:
        v11, v12 = (read(tmp_path, rid, model) for model in (
            forecast.DIRT_OPPONENT_MODEL, forecast.DIRT_OPPONENT_WEIGHT_MODEL,
        ))
        assert (v11["release_sha"], v12["release_sha"]) == (OPPONENT_SHA, WEIGHT_SHA)
        assert (v11["horses"] == v12["horses"]) is (rid != DIRT)
    path = forecast.forecast_path(tmp_path, DAY, DIRT_FALLBACK, model=forecast.DIRT_OPPONENT_WEIGHT_MODEL)
    value = read(tmp_path, DIRT_FALLBACK, forecast.DIRT_OPPONENT_WEIGHT_MODEL)
    proof = slots.read_sealed(path.parent / "inputs" / f"{value['input_sha']}.json", "input_sha")
    assert proof["target_market_prices_used"] is False and proof["parent_release_sha"] == OPPONENT_SHA
    assert proof["dirt_opponent_weight_fallback"] == WEIGHT_FALLBACK
    assert proof["dirt_opponent_weight"] == {"share": 0.95}

    again = publisher._publish_flat(DAY, stored.rows, stored.posts, stored.declared, {}, NOW, NOW, lambda: NOW,
                                    stage_refined=False, runs=tmp_path)
    assert again["races_written"] == 0 and stored.calls == ["v9", "v10", "v11", "v12"]


@pytest.mark.parametrize("offset", (None, *slots.OFFSETS))
def test_v12_time_slots_and_archived_decisions_after_rollback(offset, tmp_path, published_weight):
    stored, v12, _ = published_weight
    common.write(slots.activation_path(tmp_path), slots.seal({
        "schema_version": slots.SCHEMA, "activated_at": NOW.isoformat(),
    }, "activation_sha"))
    nominal = slots.nominal_time(DAY, POST, offset)
    observed = nominal + dt.timedelta(seconds=25)
    decided = observed + dt.timedelta(seconds=2)
    field = stored.rows.loc[stored.rows.race_id.eq(DIRT)]
    active = forecast.dirt_opponent_weight_activation_path(tmp_path)
    active.unlink()
    saved = []
    for model, sha, event, probability in (
        (forecast.DIRT_OPPONENT_MODEL, OPPONENT_SHA, "v11", stronger_second()),
        (forecast.DIRT_OPPONENT_WEIGHT_MODEL, WEIGHT_SHA, "v12", _v12_dirt_probability()),
    ):
        if model == forecast.DIRT_OPPONENT_WEIGHT_MODEL:
            common.write(active, v12)
        quote = _official_quote(field, offset, nominal, observed, event)
        decision = slots.build(tmp_path, DAY, DIRT, offset, quote, decided=decided)
        assert (decision["model_version"], decision["release_sha"]) == (model, sha)
        for horse, values in zip(decision["rows"], probability, strict=True):
            assert tuple(horse[h] for h in forecast.PROBABILITIES) == pytest.approx(values)
            assert horse["win_expected_return"] == pytest.approx(values[0] * 8)
            assert horse["place_expected_return_low"] == pytest.approx(values[2] * 2)
            assert horse["place_expected_return_high"] == pytest.approx(values[2] * 3)
        path = common.write(tmp_path / event / slots.DECISION, decision, immutable=True)
        saved.append((path, decision))

    for path, decision in saved:
        assert slots.read_decision(tmp_path, path, DAY, DIRT, offset, now=decided) == decision
    active.unlink()
    assert slots.read_probability(tmp_path, DAY, DIRT, now=decided, post=POST)["release_sha"] == OPPONENT_SHA
    for path, decision in saved:
        assert slots.read_decision(tmp_path, path, DAY, DIRT, offset, now=decided) == decision


def test_flat_api_uses_v12_and_keeps_all_probability_heads_under_quote_changes(monkeypatch, tmp_path, published_weight):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    stored, _, _ = published_weight
    monkeypatch.setattr(api, "ROOT", tmp_path)
    time = SimpleNamespace(now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=time, UTC=dt.UTC))
    monkeypatch.setattr(api, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=POST))
    monkeypatch.setattr(api, "race_track_type", lambda _, rid: "芝" if rid == TURF else "ダート")
    monkeypatch.setattr(api, "current_entry_keys", lambda _, rid: set(
        stored.rows.loc[stored.rows.race_id.eq(rid), ["horse_id", "horse_number"]].itertuples(index=False, name=None),
    ))
    monkeypatch.setattr(api, "latest_quote", lambda *_args, **_kwargs: None)
    unpriced, turf, fallback = (api.stable_forecast(rid, None) for rid in (DIRT, TURF, DIRT_FALLBACK))
    assert all(item.status == "ready" and item.model_version == forecast.DIRT_OPPONENT_WEIGHT_MODEL
               for item in (unpriced, turf, fallback))
    assert unpriced.horses[0].win_probability == pytest.approx(_v12_dirt_probability()[0, 0])
    assert turf.horses[1].win_probability == stronger_second()[1, 0]
    assert fallback.horses[0].win_probability == uniform()[0, 0]

    for win, low, high in ((8, 2, 3), (12, 4, 5)):
        def quote(_root, _race, field, *, now, win=win, low=low, high=high):
            prices = dict.fromkeys(field, SimpleNamespace(win=win, place_low=low, place_high=high))
            return SimpleNamespace(prices=prices, official_at=now, observed_at=now)

        monkeypatch.setattr(api, "latest_quote", quote)
        priced = api.stable_forecast(DIRT, None)
        for old, current in zip(unpriced.horses, priced.horses, strict=True):
            assert all(getattr(old, name) == getattr(current, name) for name in forecast.PROBABILITIES)
            assert old.win_expected_return is None
            assert current.win_expected_return == pytest.approx(current.win_probability * win)
            assert current.place_expected_return_low == pytest.approx(current.top3_probability * low)
            assert current.place_expected_return_high == pytest.approx(current.top3_probability * high)

    forecast.dirt_opponent_weight_activation_path(tmp_path).unlink()
    restored = api.stable_forecast(DIRT, None)
    assert restored.status == "ready" and restored.model_version == forecast.DIRT_OPPONENT_MODEL
    assert restored.horses[0].win_probability == stronger_second()[0, 0]
