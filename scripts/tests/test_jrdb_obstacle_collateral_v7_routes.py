import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests import test_jrdb_obstacle_form_v4_routes as form
from scripts.tests import test_jrdb_recent_teacher_routes as recent
from scripts.tests import test_jrdb_turf_amplified_obstacle_shift_routes as shift
from scripts.tests import test_jrdb_turf_connection_routes as flat
from scripts.tests.test_jrdb_adopted_draw_and_idm_routes import (
    BASELINE_SHA,
    DAY,
    JUMP,
    NOW,
    PARTIAL_FIELD,
    POST,
    activate,
    draw_activation,
    flat_parents,
    stronger_first,
    uniform,
)
from scripts.tests.test_jrdb_adopted_pace_clock_routes import (
    pace_activation,
    read,
    stronger_second,
    stub_package,
)

published_form = shift.published_form
published_recent_obstacle = shift.published_recent_obstacle
shifted = shift.shifted

CANDIDATE = "b580fd891cd21616"
FALLBACK = {form.FORM_FALLBACK: "OBSTACLE_COLLATERAL_HISTORY_UNAVAILABLE"}


def _enable(root, parent, *, effective=DAY, parent_sha=None, base_sha=None, track=None):
    manifest = common.seal(
        {
            "model": forecast.OBSTACLE_COLLATERAL_MODEL,
            "model_year": DAY.year,
            "track_code": forecast.OBSTACLE_TRACK_CODE,
            "base_release_sha": parent["base_release_sha"],
            "parent_release_sha": parent["release_sha"],
        },
        "release_sha",
    )
    common.write(forecast.obstacle_collateral_release_path(root), manifest)
    active = activate(
        forecast.obstacle_collateral_activation_path(root),
        manifest["model"],
        manifest["release_sha"],
        effective=effective,
        track_code=forecast.OBSTACLE_TRACK_CODE if track is None else track,
        base_release_sha=base_sha or parent["base_release_sha"],
        obstacle_shift_release_sha=parent_sha or parent["release_sha"],
    )
    return manifest, active


def test_collateral_obstacle_effective_date_exact_parent_and_independent_flat(
    tmp_path, shifted
):
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    pace_activation(tmp_path)
    recent._activate_turf_clock(tmp_path)
    recent._activate_opponent(tmp_path)
    recent.flat_routes._activate_weight(tmp_path)
    recent._activate_flat(tmp_path)
    shift._flat_marker(tmp_path)
    connection = flat.connection_marker(tmp_path)
    following = DAY + dt.timedelta(days=1)
    parent = shifted.active
    _, child = _enable(tmp_path, parent, effective=following)
    assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == parent
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == child
    assert forecast.release_for(tmp_path, following, now=NOW) == connection

    for bad in (
        {"parent_sha": BASELINE_SHA},
        {"base_sha": parent["release_sha"]},
        {"track": "3"},
    ):
        _enable(tmp_path, parent, effective=following, **bad)
        with pytest.raises(
            ValueError, match="OBSTACLE_COLLATERAL_PARENT_RELEASE_CHANGED"
        ):
            forecast.obstacle_release_for(tmp_path, following, now=NOW)
        assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == parent
        assert forecast.release_for(tmp_path, following, now=NOW) == connection

    _enable(tmp_path, parent, effective=following)
    marker = forecast.obstacle_shift_activation_path(tmp_path)
    saved_bytes = marker.read_bytes()
    marker.unlink()
    with pytest.raises(ValueError, match="OBSTACLE_COLLATERAL_PARENT_RELEASE_CHANGED"):
        forecast.obstacle_release_for(tmp_path, following, now=NOW)
    marker.write_bytes(saved_bytes)
    forecast.obstacle_collateral_activation_path(tmp_path).unlink()
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == parent
    assert forecast.release_for(tmp_path, following, now=NOW) == connection


def _publish(data):
    return publisher._publish_obstacle(
        DAY, data.rows, data.posts, data.declared, {}, NOW, NOW, lambda: NOW
    )


@pytest.fixture
def collateral(tmp_path, monkeypatch, shifted):
    manifest, active = _enable(tmp_path, shifted.active)
    older = {
        forecast.OBSTACLE_MODEL: np.vstack((uniform(), uniform())),
        forecast.OBSTACLE_IDM_MODEL: np.vstack((stronger_first(), stronger_first())),
        forecast.OBSTACLE_CLOCK_MODEL: np.vstack(
            (stronger_second(), stronger_second())
        ),
        forecast.OBSTACLE_FORM_MODEL: np.vstack((form._form_pick(), stronger_second())),
        forecast.OBSTACLE_SUPPORT_MODEL: np.vstack(
            (stronger_first(), stronger_second())
        ),
        forecast.OBSTACLE_SHIFT_MODEL: np.vstack(
            (stronger_second(), stronger_second())
        ),
    }
    snapshots = {
        path: content
        for model in older
        for path, content in recent._snapshot_bytes(tmp_path, JUMP, model).items()
    }
    calls = []

    def predict(
        root, release, rows, day, cutoff, *, on_v1, on_v2, on_v3, on_v4, on_v5, on_v6
    ):
        assert (root, release, day, cutoff) == (tmp_path, manifest, DAY, NOW)
        races = rows.race_id.unique().tolist()
        assert races in ([JUMP, form.FORM_FALLBACK], [JUMP])
        calls.append(release["release_sha"])
        proof = {"recent_formal_sed": [], "previous_runs_sha": BASELINE_SHA}
        runner_indices = (
            rows.horse_number.to_numpy()
            - 1
            + 8 * rows.race_id.eq(form.FORM_FALLBACK).to_numpy()
        )
        for callback, values in zip(
            (on_v1, on_v2, on_v3, on_v4, on_v5, on_v6), older.values(), strict=True
        ):
            callback(values[runner_indices], proof)
        return np.vstack((stronger_first(), stronger_second()))[runner_indices], {
            **proof,
            "parent_release_sha": shifted.active["release_sha"],
            "collateral_recipe": CANDIDATE,
            "fallback_races": FALLBACK,
        }

    stub_package(monkeypatch, "stable_obstacle_collateral_release", predict=predict)
    data = shifted.data
    result = _publish(data)
    return SimpleNamespace(
        data=data,
        manifest=manifest,
        active=active,
        parent=shifted.active,
        snapshots=snapshots,
        calls=calls,
        result=result,
    )


def test_collateral_publisher_archives_v7_with_v6_fallback_and_ancestors(
    tmp_path, collateral
):
    assert collateral.result == {
        "status": "STABLE_OBSTACLE_READY",
        "races_written": 2,
        "model_version": forecast.OBSTACLE_COLLATERAL_MODEL,
        "incomplete_fields": [PARTIAL_FIELD],
    }
    assert all(
        path.read_bytes() == before for path, before in collateral.snapshots.items()
    )
    for race, changed in ((JUMP, True), (form.FORM_FALLBACK, False)):
        current = read(tmp_path, race, forecast.OBSTACLE_COLLATERAL_MODEL)
        parent = read(tmp_path, race, forecast.OBSTACLE_SHIFT_MODEL)
        assert current["release_sha"] == collateral.active["release_sha"]
        assert current["track_code"] == forecast.OBSTACLE_TRACK_CODE
        assert (current["horses"] != parent["horses"]) is changed
        proof = recent._proof(tmp_path, race, current)
        assert proof["target_market_prices_used"] is False
        assert (
            proof["predictor"]["parent_release_sha"] == collateral.parent["release_sha"]
        )
        assert proof["predictor"]["collateral_recipe"] == CANDIDATE
        assert proof["predictor"]["fallback_races"] == FALLBACK
    assert not forecast.forecast_path(
        tmp_path, DAY, PARTIAL_FIELD, model=forecast.OBSTACLE_COLLATERAL_MODEL
    ).exists()
    data = collateral.data
    complete = SimpleNamespace(
        rows=data.rows.loc[~data.rows.race_id.eq(PARTIAL_FIELD)],
        posts=data.posts,
        declared=data.declared,
    )
    assert _publish(complete)["races_written"] == 0
    assert collateral.calls == [collateral.active["release_sha"]]


def test_collateral_can_restore_v6_snapshot_when_ancestor_output_missing(
    tmp_path, collateral
):
    v6 = forecast.forecast_path(
        tmp_path, DAY, JUMP, model=forecast.OBSTACLE_SHIFT_MODEL
    )
    v7 = forecast.forecast_path(
        tmp_path, DAY, JUMP, model=forecast.OBSTACLE_COLLATERAL_MODEL
    )
    v7_before = v7.read_bytes()
    v6.unlink()
    assert _publish(collateral.data)["races_written"] == 0
    assert v6.is_file()
    assert (
        read(tmp_path, JUMP, forecast.OBSTACLE_SHIFT_MODEL)["release_sha"]
        == (collateral.parent["release_sha"])
    )
    assert v7.read_bytes() == v7_before
    assert collateral.calls == [collateral.active["release_sha"]] * 2


def test_collateral_live_api_quotes_change_expected_return_only_and_restores_v6(
    tmp_path, monkeypatch, collateral
):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    rows = collateral.data.rows.loc[lambda frame: frame.race_id.eq(JUMP)]
    field = set(rows[["horse_id", "horse_number"]].itertuples(index=False, name=None))
    clock = SimpleNamespace(now=lambda _: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=clock, UTC=dt.UTC))
    monkeypatch.setattr(
        api,
        "get_race",
        lambda *_: SimpleNamespace(race_date=DAY, post_time=POST, track_type="障害"),
    )
    monkeypatch.setattr(api, "current_entry_keys", lambda *_: field)
    monkeypatch.setattr(api, "latest_quote", lambda *_, **__: None)
    original = api.stable_forecast(JUMP, None)
    assert (original.status, original.model_version) == (
        "ready",
        forecast.OBSTACLE_COLLATERAL_MODEL,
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
        priced = api.stable_forecast(JUMP, None)
        for before, after in zip(original.horses, priced.horses, strict=True):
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

    forecast.obstacle_collateral_activation_path(tmp_path).unlink()
    restored = api.stable_forecast(JUMP, None)
    assert (restored.status, restored.model_version) == (
        "ready",
        forecast.OBSTACLE_SHIFT_MODEL,
    )
    assert forecast.forecast_path(
        tmp_path, DAY, JUMP, model=forecast.OBSTACLE_COLLATERAL_MODEL
    ).is_file()
