import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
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
    obstacle_manifests,
    roster,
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

FORM_FALLBACK = "202605050105"


def _activate_form(root, v1, v2, v3, *, effective=DAY, clock_sha=None, base_sha=None):
    manifest = common.seal({
        "model": forecast.OBSTACLE_FORM_MODEL,
        "model_year": DAY.year,
        "track_code": forecast.OBSTACLE_TRACK_CODE,
        "base_release_sha": v1["release_sha"],
        "idm_release_sha": v2["release_sha"],
        "parent_release_sha": v3["release_sha"],
    }, "release_sha")
    common.write(forecast.obstacle_form_release_path(root), manifest)
    receipt = activate(
        forecast.obstacle_form_activation_path(root), forecast.OBSTACLE_FORM_MODEL,
        manifest["release_sha"], effective=effective, track_code=forecast.OBSTACLE_TRACK_CODE,
        base_release_sha=base_sha or v1["release_sha"], obstacle_clock_release_sha=clock_sha or v3["release_sha"],
    )
    return manifest, receipt


def _form_pick():
    values = uniform()
    values[1:3, :] += [[-.025], [.025]]
    return values


def test_form_activation_uses_effective_date_and_pinned_clock_chain(tmp_path):
    v1, v2, _, _ = obstacle_manifests(tmp_path)
    v3, clock = clock_activation(tmp_path, v1, v2)
    following = DAY + dt.timedelta(days=1)
    _, form = _activate_form(tmp_path, v1, v2, v3, effective=following)
    flat_parents(tmp_path)
    draw_activation(tmp_path)
    pace = pace_activation(tmp_path)

    assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == clock
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == form
    assert forecast.release_for(tmp_path, following, now=NOW) == pace

    for bad_parent in ({"clock_sha": BASELINE_SHA}, {"base_sha": BASELINE_SHA}):
        _activate_form(tmp_path, v1, v2, v3, effective=following, **bad_parent)
        with pytest.raises(ValueError, match="PARENT_RELEASE_CHANGED"):
            forecast.obstacle_release_for(tmp_path, following, now=NOW)
        assert forecast.obstacle_release_for(tmp_path, DAY, now=NOW) == clock

    forecast.obstacle_form_activation_path(tmp_path).unlink()
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == clock


@pytest.fixture
def published_form(tmp_path, monkeypatch):
    v1, v2, _, _ = obstacle_manifests(tmp_path)
    v3, _ = clock_activation(tmp_path, v1, v2)
    v4, _ = _activate_form(tmp_path, v1, v2, v3)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    rows = roster([(JUMP, 3, 8, 8), (FORM_FALLBACK, 3, 8, 8), (PARTIAL_FIELD, 3, 8, 7)])
    posts, declared = dict.fromkeys(rows.race_id.unique(), POST), dict.fromkeys(rows.race_id.unique(), 8)
    lineage = tuple(zip((v1, v2, v3), (uniform(), stronger_first(), stronger_second()), strict=True))
    proofs = [{"recent_formal_sed": [], "previous_runs_sha": BASELINE_SHA, "source_example": f"v{i}"}
              for i in (1, 2, 3)]
    immutable = {}
    for (release, probabilities), proof in zip(lineage, proofs, strict=True):
        model = release["model"]
        assert publisher._write_obstacle_forecast(
            DAY, rows.loc[rows.race_id.eq(JUMP)], probabilities, proof, model, release["release_sha"],
            {JUMP}, posts, declared, NOW, {}, lambda: NOW,
        ) == 1
        path = forecast.forecast_path(tmp_path, DAY, JUMP, model=model)
        immutable[path] = path.read_bytes()

    calls = []

    def predict(root, release, frame, day, cutoff, *, on_v1, on_v2, on_v3):
        assert (root, release, day, cutoff) == (tmp_path, v4, DAY, NOW)
        assert frame.race_id.unique().tolist() == [JUMP, FORM_FALLBACK]
        calls.append(release["release_sha"])
        for callback, (_, probabilities), proof in zip((on_v1, on_v2, on_v3), lineage, proofs, strict=True):
            callback(np.tile(probabilities, (2, 1)), proof)
        return np.vstack((_form_pick(), stronger_second())), {
            **proofs[-1], "fallback_races": {FORM_FALLBACK: "OBSTACLE_FORM_HISTORY_UNAVAILABLE"},
        }

    stub_package(monkeypatch, "stable_obstacle_form_release", predict=predict)
    result = publisher._publish_obstacle(DAY, rows, posts, declared, {}, NOW, NOW, lambda: NOW)
    return SimpleNamespace(rows=rows, posts=posts, declared=declared, immutable=immutable,
                           calls=calls, result=result, releases=(v1, v2, v3, v4))


def test_form_publisher_retains_three_parent_versions_and_writes_v4_fallback(tmp_path, published_form):
    result = published_form.result
    assert result["model_version"] == forecast.OBSTACLE_FORM_MODEL
    assert result["races_written"] == 2 and result["incomplete_fields"] == [PARTIAL_FIELD]
    assert all(path.read_bytes() == previous for path, previous in published_form.immutable.items())
    for release in published_form.releases:
        archived = read(tmp_path, FORM_FALLBACK, release["model"])
        assert archived["release_sha"] == release["release_sha"]
        assert archived["track_code"] == forecast.OBSTACLE_TRACK_CODE
    parent = read(tmp_path, FORM_FALLBACK, forecast.OBSTACLE_CLOCK_MODEL)
    current = read(tmp_path, FORM_FALLBACK, forecast.OBSTACLE_FORM_MODEL)
    assert current["horses"] == parent["horses"]
    assert read(tmp_path, JUMP, forecast.OBSTACLE_FORM_MODEL)["horses"] != read(
        tmp_path, JUMP, forecast.OBSTACLE_CLOCK_MODEL,
    )["horses"]
    prediction = forecast.forecast_path(tmp_path, DAY, FORM_FALLBACK, model=forecast.OBSTACLE_FORM_MODEL)
    proof = common.sealed(common.read(prediction.parent / "inputs" / f"{current['input_sha']}.json"), "input_sha")
    assert proof["predictor"]["fallback_races"] == {FORM_FALLBACK: "OBSTACLE_FORM_HISTORY_UNAVAILABLE"}
    assert proof["target_market_prices_used"] is False
    for release in published_form.releases:
        assert not forecast.forecast_path(tmp_path, DAY, PARTIAL_FIELD, model=release["model"]).exists()

    complete = published_form.rows.loc[~published_form.rows.race_id.eq(PARTIAL_FIELD)]
    repeated = publisher._publish_obstacle(DAY, complete, published_form.posts, published_form.declared,
                                           {}, NOW, NOW, lambda: NOW)
    assert repeated["races_written"] == 0 and len(published_form.calls) == 1


def test_form_api_keeps_probabilities_when_official_odds_change_and_restores_v3(monkeypatch, tmp_path, published_form):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    frozen = SimpleNamespace(now=lambda _tz: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=frozen, UTC=dt.UTC))
    monkeypatch.setattr(api, "get_race", lambda *_: SimpleNamespace(race_date=DAY, post_time=POST))
    monkeypatch.setattr(api, "race_track_type", lambda *_: "障害")
    monkeypatch.setattr(api, "current_entry_keys", lambda _, rid: set(
        published_form.rows.loc[published_form.rows.race_id.eq(rid), ["horse_id", "horse_number"]]
        .itertuples(index=False, name=None),
    ))
    monkeypatch.setattr(api, "latest_quote", lambda *_args, **_kwargs: None)
    original = api.stable_forecast(JUMP, None)
    assert original.status == "ready" and original.model_version == forecast.OBSTACLE_FORM_MODEL

    def quote(_root, _race, field, *, now):
        return SimpleNamespace(prices=dict.fromkeys(field, SimpleNamespace(win=8, place_low=2, place_high=3)),
                               official_at=now, observed_at=now)

    monkeypatch.setattr(api, "latest_quote", quote)
    priced = api.stable_forecast(JUMP, None)
    for initial, updated in zip(original.horses, priced.horses, strict=True):
        for head in forecast.PROBABILITIES:
            assert getattr(initial, head) == getattr(updated, head)
        assert initial.win_expected_return is None
        assert updated.win_expected_return == pytest.approx(updated.win_probability * 8)
        assert updated.place_expected_return_low == pytest.approx(updated.top3_probability * 2)
        assert updated.place_expected_return_high == pytest.approx(updated.top3_probability * 3)

    forecast.obstacle_form_activation_path(tmp_path).unlink()
    restored = api.stable_forecast(JUMP, None)
    assert restored.status == "ready" and restored.model_version == forecast.OBSTACLE_CLOCK_MODEL
    assert restored.horses[1].win_probability == stronger_second()[1, 0]
    assert all(path.read_bytes() == previous for path, previous in published_form.immutable.items())
