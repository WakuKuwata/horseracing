import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast, stable_slots as slots

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests import test_jrdb_recent_teacher_routes as recent
from scripts.tests.test_jrdb_adopted_draw_and_idm_routes import (
    BASELINE_SHA,
    DAY,
    DIRT,
    JUMP,
    NOW,
    PARTIAL_FIELD,
    POST,
    activate,
    stronger_first,
    uniform,
)
from scripts.tests.test_jrdb_adopted_pace_clock_routes import (
    read,
    stronger_second,
    stub_package,
)
from scripts.tests.test_jrdb_dirt_opponent_v11_routes import (
    DIRT_FALLBACK,
    _official_quote,
)
from scripts.tests.test_jrdb_obstacle_form_v4_routes import FORM_FALLBACK
from scripts.tests.test_jrdb_turf_clock_v10_routes import TURF

published_v11 = recent.published_v11
published_weight = recent.published_weight
published_form = recent.published_form
published_recent_flat = recent.published_recent_flat
published_recent_obstacle = recent.published_recent_obstacle

FLAT_SHA = "6" * 64


def _flat_marker(
    root, *, effective=DAY, parent_sha=recent.FLAT_SHA, base_sha=BASELINE_SHA
):
    return activate(
        forecast.turf_matchup_amplified_activation_path(root),
        forecast.TURF_MATCHUP_AMPLIFIED_MODEL,
        FLAT_SHA,
        effective=effective,
        base_release_sha=base_sha,
        flat_recent_teacher_release_sha=parent_sha,
    )


def _obstacle_marker(root, parent, *, effective=DAY, parent_sha=None, base_sha=None):
    release = common.seal(
        {
            "model": forecast.OBSTACLE_SHIFT_MODEL,
            "model_year": DAY.year,
            "track_code": forecast.OBSTACLE_TRACK_CODE,
            "base_release_sha": parent["base_release_sha"],
            "parent_release_sha": parent["release_sha"],
        },
        "release_sha",
    )
    common.write(forecast.obstacle_shift_release_path(root), release)
    active = activate(
        forecast.obstacle_shift_activation_path(root),
        forecast.OBSTACLE_SHIFT_MODEL,
        release["release_sha"],
        effective=effective,
        track_code=forecast.OBSTACLE_TRACK_CODE,
        base_release_sha=base_sha or parent["base_release_sha"],
        obstacle_support_release_sha=parent_sha or parent["release_sha"],
    )
    return release, active


def test_turf_amplification_effective_day_and_exact_parent(
    tmp_path, published_recent_flat
):
    before = forecast.release_for(tmp_path, DAY, now=NOW)
    following = DAY + dt.timedelta(days=1)
    child = _flat_marker(tmp_path, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == before
    assert forecast.release_for(tmp_path, following, now=NOW) == child

    for changed in ({"parent_sha": BASELINE_SHA}, {"base_sha": recent.FLAT_SHA}):
        _flat_marker(tmp_path, effective=following, **changed)
        with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
            forecast.release_for(tmp_path, following, now=NOW)

    forecast.turf_matchup_amplified_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, following, now=NOW) == before


def test_obstacle_shift_effective_day_and_exact_parent(
    tmp_path, published_recent_obstacle
):
    before = forecast.obstacle_release_for(tmp_path, DAY, now=NOW)
    following = DAY + dt.timedelta(days=1)
    parent = published_recent_obstacle.release
    _, child = _obstacle_marker(tmp_path, parent, effective=following)
    assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == before
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == child

    for changed in ({"parent_sha": BASELINE_SHA}, {"base_sha": parent["release_sha"]}):
        _obstacle_marker(tmp_path, parent, effective=following, **changed)
        with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
            forecast.obstacle_release_for(tmp_path, following, now=NOW)

    forecast.obstacle_shift_activation_path(tmp_path).unlink()
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == before


@pytest.fixture
def amplified(tmp_path, monkeypatch, published_recent_flat):
    child = _flat_marker(tmp_path)
    parent = forecast.flat_recent_teacher_activation(tmp_path, now=NOW)
    grandparent = forecast.dirt_opponent_weight_activation(tmp_path, now=NOW)
    data = published_recent_flat.stored
    old = recent._snapshot_bytes(tmp_path, TURF, forecast.FLAT_RECENT_TEACHER_MODEL)
    data.calls.clear()

    def mix(
        root,
        active,
        v13,
        v12,
        rows,
        sizes,
        current,
        previous,
        *,
        parent_fallback,
        on_fallback,
        on_proof,
    ):
        assert (root, active, v13, v12) == (tmp_path, child, parent, grandparent)
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(
            current, np.vstack((stronger_first(), uniform(), uniform()))
        )
        np.testing.assert_array_equal(
            previous,
            np.vstack(
                (
                    recent.flat_routes._v12_dirt_probability(),
                    stronger_second(),
                    uniform(),
                )
            ),
        )
        assert parent_fallback[DIRT_FALLBACK] == recent.FLAT_FALLBACK[DIRT_FALLBACK]
        turf = rows.track_code.eq(1).to_numpy()
        out = current.copy()
        out[turf] += current[turf] - previous[turf]
        on_fallback({})
        on_proof({"applied_races": 1})
        data.calls.append("v14")
        return out

    stub_package(monkeypatch, "stable_turf_matchup_amplified_release", mix=mix)
    result = publisher._publish_flat(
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
    return SimpleNamespace(data=data, child=child, old=old, result=result)


def test_flat_child_is_published_with_both_ancestors_and_stable_dirt(
    tmp_path, amplified
):
    assert amplified.result["races_written"] == 3
    assert amplified.data.calls == ["v9", "v10", "v11", "v12", "v13", "v14"]
    assert all(path.read_bytes() == content for path, content in amplified.old.items())
    for race, changed in ((TURF, True), (DIRT, False), (DIRT_FALLBACK, False)):
        v13 = read(tmp_path, race, forecast.FLAT_RECENT_TEACHER_MODEL)
        v14 = read(tmp_path, race, forecast.TURF_MATCHUP_AMPLIFIED_MODEL)
        assert v14["release_sha"] == FLAT_SHA
        assert (v14["horses"] != v13["horses"]) is changed
        proof = recent._proof(tmp_path, race, v14)
        assert proof["target_market_prices_used"] is False
        assert proof["parent_release_sha"] == recent.FLAT_SHA
        assert proof["recent_teacher_fallback"] == recent.FLAT_FALLBACK
        assert proof["turf_amplified"] == {"applied_races": 1}

    data = amplified.data
    second = publisher._publish_flat(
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
    assert second["races_written"] == 0
    assert data.calls.count("v14") == 1


@pytest.fixture
def shifted(tmp_path, monkeypatch, published_recent_obstacle):
    parent = published_recent_obstacle.release
    release, child = _obstacle_marker(tmp_path, parent)
    data = published_recent_obstacle.stored
    old = recent._snapshot_bytes(tmp_path, JUMP, forecast.OBSTACLE_SUPPORT_MODEL)
    calls = []

    def predict(
        root, manifest, rows, day, cutoff, *, on_v1, on_v2, on_v3, on_v4, on_v5
    ):
        assert (root, manifest, day, cutoff) == (tmp_path, release, DAY, NOW)
        assert rows.race_id.unique().tolist() == [JUMP, FORM_FALLBACK]
        proof = {"recent_formal_sed": [], "previous_runs_sha": BASELINE_SHA}
        parent_values = (
            np.tile(uniform(), (2, 1)),
            np.tile(stronger_first(), (2, 1)),
            np.tile(stronger_second(), (2, 1)),
            np.vstack((recent.obstacle_routes._form_pick(), stronger_second())),
            np.vstack((stronger_first(), stronger_second())),
        )
        for callback, values in zip(
            (on_v1, on_v2, on_v3, on_v4, on_v5), parent_values, strict=True
        ):
            callback(values, proof)
        calls.append("v6")
        return np.tile(stronger_second(), (2, 1)), {
            **proof,
            "fallback_races": {FORM_FALLBACK: "OBSTACLE_SHIFT_PARENT_FALLBACK"},
        }

    stub_package(monkeypatch, "stable_obstacle_shift_release", predict=predict)
    result = publisher._publish_obstacle(
        DAY, data.rows, data.posts, data.declared, {}, NOW, NOW, lambda: NOW
    )
    return SimpleNamespace(old=old, result=result, active=child, data=data, calls=calls)


def test_obstacle_child_keeps_v5_snapshots_and_skips_incomplete_field(
    tmp_path, shifted
):
    assert shifted.result["races_written"] == 2
    assert shifted.result["incomplete_fields"] == [PARTIAL_FIELD]
    assert all(path.read_bytes() == content for path, content in shifted.old.items())
    for race, changed in ((JUMP, True), (FORM_FALLBACK, False)):
        v5 = read(tmp_path, race, forecast.OBSTACLE_SUPPORT_MODEL)
        v6 = read(tmp_path, race, forecast.OBSTACLE_SHIFT_MODEL)
        assert v6["release_sha"] == shifted.active["release_sha"]
        assert v6["track_code"] == forecast.OBSTACLE_TRACK_CODE
        assert (v6["horses"] != v5["horses"]) is changed
        proof = recent._proof(tmp_path, race, v6)
        assert proof["target_market_prices_used"] is False
        assert proof["predictor"]["fallback_races"] == {
            FORM_FALLBACK: "OBSTACLE_SHIFT_PARENT_FALLBACK"
        }

    data = shifted.data
    complete = data.rows.loc[~data.rows.race_id.eq(PARTIAL_FIELD)]
    result = publisher._publish_obstacle(
        DAY, complete, data.posts, data.declared, {}, NOW, NOW, lambda: NOW
    )
    assert result["races_written"] == 0
    assert shifted.calls == ["v6"]


@pytest.mark.parametrize("offset", (None, *slots.OFFSETS))
def test_new_flat_file_serves_all_slots_and_remains_readable_after_rollback(
    offset, tmp_path, amplified
):
    common.write(
        slots.activation_path(tmp_path),
        slots.seal(
            {
                "schema_version": slots.SCHEMA,
                "activated_at": NOW.isoformat(),
            },
            "activation_sha",
        ),
    )
    official = slots.nominal_time(DAY, POST, offset)
    observed = official + dt.timedelta(seconds=25)
    decided = observed + dt.timedelta(seconds=2)
    turf = amplified.data.rows.loc[amplified.data.rows.race_id.eq(TURF)]
    quote = {
        **_official_quote(turf, offset, official, observed, "v14"),
        "race_id": TURF,
    }
    decision = slots.build(tmp_path, DAY, TURF, offset, quote, decided=decided)
    assert (decision["model_version"], decision["release_sha"]) == (
        forecast.TURF_MATCHUP_AMPLIFIED_MODEL,
        FLAT_SHA,
    )
    probabilities = 2 * uniform() - stronger_second()
    for row, values in zip(decision["rows"], probabilities, strict=True):
        assert [row[h] for h in forecast.PROBABILITIES] == pytest.approx(values)
        assert row["win_expected_return"] == pytest.approx(values[0] * 8)
        assert row["place_expected_return_low"] == pytest.approx(values[2] * 2)
        assert row["place_expected_return_high"] == pytest.approx(values[2] * 3)

    path = common.write(
        tmp_path / quote["event_key"] / slots.DECISION, decision, immutable=True
    )
    forecast.turf_matchup_amplified_activation_path(tmp_path).unlink()
    parent = slots.read_probability(tmp_path, DAY, TURF, now=decided, post=POST)
    assert parent["model_version"] == forecast.FLAT_RECENT_TEACHER_MODEL
    assert (
        slots.read_decision(tmp_path, path, DAY, TURF, offset, now=decided) == decision
    )


@pytest.mark.parametrize(
    ("fixture_name", "race", "track", "child_name"),
    (
        ("amplified", TURF, "芝", "TURF_MATCHUP_AMPLIFIED_MODEL"),
        ("shifted", JUMP, "障害", "OBSTACLE_SHIFT_MODEL"),
    ),
)
def test_new_models_use_jra_quotes_only_for_expected_return(
    fixture_name,
    race,
    track,
    child_name,
    tmp_path,
    monkeypatch,
    request,
):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    data = request.getfixturevalue(fixture_name)
    rows = data.data.rows
    field = set(
        rows.loc[rows.race_id.eq(race), ["horse_id", "horse_number"]].itertuples(
            index=False, name=None
        )
    )
    frozen = SimpleNamespace(
        now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat
    )
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=frozen, UTC=dt.UTC))
    monkeypatch.setattr(
        api,
        "get_race",
        lambda *_: SimpleNamespace(race_date=DAY, post_time=POST, track_type=track),
    )
    monkeypatch.setattr(api, "current_entry_keys", lambda *_: field)
    monkeypatch.setattr(api, "latest_quote", lambda *_args, **_kwargs: None)
    baseline = api.stable_forecast(race, None)
    assert (baseline.status, baseline.model_version) == (
        "ready",
        getattr(forecast, child_name),
    )

    for win, low, high in ((8, 2, 3), (12, 4, 5)):
        prices = dict.fromkeys(
            field, SimpleNamespace(win=win, place_low=low, place_high=high)
        )
        quote = SimpleNamespace(prices=prices, official_at=NOW, observed_at=NOW)
        monkeypatch.setattr(api, "latest_quote", lambda *_args, **_kwargs: quote)
        result = api.stable_forecast(race, None)
        assert result.model_version == baseline.model_version
        for prior, row in zip(baseline.horses, result.horses, strict=True):
            assert all(
                getattr(row, head) == getattr(prior, head)
                for head in forecast.PROBABILITIES
            )
            assert row.win_expected_return == pytest.approx(row.win_probability * win)
            assert row.place_expected_return_low == pytest.approx(
                row.top3_probability * low
            )
            assert row.place_expected_return_high == pytest.approx(
                row.top3_probability * high
            )
