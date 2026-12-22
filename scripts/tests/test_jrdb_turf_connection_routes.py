import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast, stable_slots as slots

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests import test_jrdb_recent_teacher_routes as recent
from scripts.tests import test_jrdb_turf_amplified_obstacle_shift_routes as rollout
from scripts.tests.test_jrdb_adopted_draw_and_idm_routes import (
    BASELINE_SHA,
    DAY,
    DIRT,
    NOW,
    POST,
    activate,
    stronger_first,
)
from scripts.tests.test_jrdb_adopted_pace_clock_routes import (
    clock_activation,
    read,
    stub_package,
)
from scripts.tests.test_jrdb_dirt_opponent_v11_routes import (
    DIRT_FALLBACK,
    _official_quote,
)
from scripts.tests.test_jrdb_turf_clock_v10_routes import TURF

published_v11 = rollout.published_v11
published_weight = rollout.published_weight
published_recent_flat = rollout.published_recent_flat
amplified = rollout.amplified

V15_SHA = "7" * 64


def connection_marker(
    root, *, effective=DAY, parent_sha=rollout.FLAT_SHA, base_sha=BASELINE_SHA
):
    return activate(
        forecast.turf_connection_activation_path(root),
        forecast.TURF_CONNECTION_MODEL,
        V15_SHA,
        effective=effective,
        base_release_sha=base_sha,
        turf_matchup_amplified_release_sha=parent_sha,
    )


def obstacle_shift_marker(root):
    v1, v2, _, _ = recent.obstacle_manifests(root)
    v3, _ = clock_activation(root, v1, v2)
    v4, _ = recent.obstacle_routes._activate_form(root, v1, v2, v3)
    v5, _ = recent._activate_obstacle(root, (v1, v2, v3, v4))
    _, marker = rollout._obstacle_marker(root, v5)
    return marker


def test_connection_retains_parent_dates_and_obstacle_route(tmp_path, amplified):
    obstacle = obstacle_shift_marker(tmp_path)
    following = DAY + dt.timedelta(days=1)
    child = connection_marker(tmp_path, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == amplified.child
    assert forecast.release_for(tmp_path, following, now=NOW) == child
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle

    for changed in ({"parent_sha": recent.FLAT_SHA}, {"base_sha": rollout.FLAT_SHA}):
        connection_marker(tmp_path, effective=following, **changed)
        with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
            forecast.release_for(tmp_path, following, now=NOW)
        assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == obstacle

    connection_marker(tmp_path, effective=following)
    old = forecast.turf_matchup_amplified_activation_path(tmp_path)
    archived = old.read_bytes()
    old.unlink()
    with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
        forecast.release_for(tmp_path, following, now=NOW)
    old.write_bytes(archived)
    forecast.turf_connection_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, following, now=NOW) == amplified.child


@pytest.fixture
def connection(tmp_path, monkeypatch, amplified):
    child = connection_marker(tmp_path)
    old = {
        **recent._snapshot_bytes(tmp_path, TURF, forecast.TURF_MATCHUP_AMPLIFIED_MODEL),
        **recent._snapshot_bytes(tmp_path, TURF, forecast.FLAT_RECENT_TEACHER_MODEL),
    }
    data = amplified.data
    data.calls.clear()

    def mix(
        root,
        active,
        parent,
        rows,
        sizes,
        current,
        *,
        parent_fallback,
        on_fallback,
        on_proof,
    ):
        assert (root, active, parent) == (tmp_path, child, amplified.child)
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        assert parent_fallback[DIRT_FALLBACK] == recent.FLAT_FALLBACK[DIRT_FALLBACK]
        out = current.copy()
        out[rows.race_id.eq(TURF).to_numpy()] = stronger_first()
        on_fallback({})
        on_proof({"applied_fields": 1})
        data.calls.append("v15")
        return out

    stub_package(monkeypatch, "stable_turf_connection_release", mix=mix)
    result = publish(data, tmp_path)
    return SimpleNamespace(data=data, child=child, old=old, result=result)


def publish(data, tmp_path):
    return publisher._publish_flat(
        DAY,
        data.rows,
        data.posts,
        data.declared,
        {},
        NOW,
        NOW,
        lambda: NOW,
        stage_refined=False,
        runs=tmp_path,
    )


def test_connection_publisher_preserves_v14_files_and_dirt_probabilities(
    tmp_path, connection
):
    assert connection.result["races_written"] == 3
    assert connection.data.calls == ["v9", "v10", "v11", "v12", "v13", "v14", "v15"]
    assert all(path.read_bytes() == content for path, content in connection.old.items())
    for race, differs in ((TURF, True), (DIRT, False), (DIRT_FALLBACK, False)):
        parent = read(tmp_path, race, forecast.TURF_MATCHUP_AMPLIFIED_MODEL)
        result = read(tmp_path, race, forecast.TURF_CONNECTION_MODEL)
        assert result["release_sha"] == V15_SHA
        assert (result["horses"] != parent["horses"]) is differs
        proof = recent._proof(tmp_path, race, result)
        assert proof["target_market_prices_used"] is False
        assert proof["parent_release_sha"] == rollout.FLAT_SHA
        assert proof["turf_connection"] == {"applied_fields": 1}
    assert publish(connection.data, tmp_path)["races_written"] == 0
    assert connection.data.calls.count("v15") == 1


@pytest.mark.parametrize("offset", (None, *slots.OFFSETS))
def test_connection_probabilities_and_expected_return_in_every_slot(
    offset, tmp_path, connection
):
    common.write(
        slots.activation_path(tmp_path),
        slots.seal(
            {"schema_version": slots.SCHEMA, "activated_at": NOW.isoformat()},
            "activation_sha",
        ),
    )
    nominal = slots.nominal_time(DAY, POST, offset)
    observed = nominal + dt.timedelta(seconds=25)
    decided = observed + dt.timedelta(seconds=2)
    turf = connection.data.rows.loc[lambda frame: frame.race_id.eq(TURF)]
    quote = {**_official_quote(turf, offset, nominal, observed, "v15"), "race_id": TURF}
    decision = slots.build(tmp_path, DAY, TURF, offset, quote, decided=decided)
    assert (decision["model_version"], decision["release_sha"]) == (
        forecast.TURF_CONNECTION_MODEL,
        V15_SHA,
    )
    for row, values in zip(decision["rows"], stronger_first(), strict=True):
        assert [row[key] for key in forecast.PROBABILITIES] == pytest.approx(values)
        assert row["win_expected_return"] == pytest.approx(values[0] * 8)
        assert row["place_expected_return_low"] == pytest.approx(values[2] * 2)
        assert row["place_expected_return_high"] == pytest.approx(values[2] * 3)

    decision_path = common.write(
        tmp_path / quote["event_key"] / slots.DECISION, decision, immutable=True
    )
    forecast.turf_connection_activation_path(tmp_path).unlink()
    parent = slots.read_probability(tmp_path, DAY, TURF, now=decided, post=POST)
    assert parent["model_version"] == forecast.TURF_MATCHUP_AMPLIFIED_MODEL
    assert (
        slots.read_decision(tmp_path, decision_path, DAY, TURF, offset, now=decided)
        == decision
    )


def test_connection_api_prices_change_expected_return_only(
    tmp_path, monkeypatch, connection
):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    rows = connection.data.rows.loc[lambda frame: frame.race_id.eq(TURF)]
    field = set(rows[["horse_id", "horse_number"]].itertuples(index=False, name=None))
    now = SimpleNamespace(now=lambda _: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=now, UTC=dt.UTC))
    monkeypatch.setattr(
        api,
        "get_race",
        lambda *_: SimpleNamespace(race_date=DAY, post_time=POST, track_type="芝"),
    )
    monkeypatch.setattr(api, "current_entry_keys", lambda *_: field)
    monkeypatch.setattr(api, "latest_quote", lambda *_, **__: None)
    incumbent = api.stable_forecast(TURF, None)
    assert (incumbent.status, incumbent.model_version) == (
        "ready",
        forecast.TURF_CONNECTION_MODEL,
    )
    for win, low, high in ((8, 2, 3), (19, 4, 6)):
        quote = SimpleNamespace(
            prices=dict.fromkeys(
                field, SimpleNamespace(win=win, place_low=low, place_high=high)
            ),
            official_at=NOW,
            observed_at=NOW,
        )
        monkeypatch.setattr(api, "latest_quote", lambda *_, **__: quote)
        current = api.stable_forecast(TURF, None)
        for before, after in zip(incumbent.horses, current.horses, strict=True):
            assert all(
                getattr(after, key) == getattr(before, key)
                for key in forecast.PROBABILITIES
            )
            assert after.win_expected_return == pytest.approx(
                after.win_probability * win
            )
            assert after.place_expected_return_low == pytest.approx(
                after.top3_probability * low
            )
            assert after.place_expected_return_high == pytest.approx(
                after.top3_probability * high
            )
