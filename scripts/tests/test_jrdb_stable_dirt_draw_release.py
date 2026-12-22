import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_archive200 import stable_dirt_draw_release as draw


def card(race_id, track, distance):
    return pd.DataFrame({
        "race_id": [race_id] * 4,
        "track_code": [track] * 4,
        "distance": [distance] * 4,
        "frame": [1, 2, 3, 4],
        "carried_weight": [55.0, 56.5, 57.0, 56.0],
        "age": [3, 4, 5, 5],
    })


def test_only_middle_distance_dirt_is_adjusted_and_bad_input_is_a_field_fallback():
    broken = card("bad-input", 2, 1700)
    broken.loc[0, "frame"] = np.nan
    cross_track = card("bad-route", 2, 1600)
    cross_track.loc[1, "track_code"] = 1
    rows = pd.concat([card("low-boundary", 2, 1401), card("high-boundary", 2, 1800),
                      card("turf", 1, 1700), card("short", 2, 1400), card("long", 2, 1801),
                      broken, cross_track], ignore_index=True)
    baseline = np.tile([.25, .5, .75], (len(rows), 1))
    sizes = np.full(7, 4)
    coef = [[.15, -.1, .1, -.2], [.2, .04, -.1, 0], [-.2, -.25, .16, 0]]
    reports = []
    result = draw.apply(rows, sizes, baseline, coef, on_fallback=reports.append)

    for field in (result[:4], result[4:8]):
        assert not np.array_equal(field, baseline[:4])
        np.testing.assert_allclose(field.sum(axis=0), [1, 2, 3], rtol=0, atol=1e-12)
        assert (np.diff(field, axis=1) >= 0).all()
    np.testing.assert_array_equal(result[8:], baseline[8:])
    assert reports == [{"bad-input": "DIRT_DRAW_INPUT_INCOMPLETE", "bad-route": "DIRT_DRAW_ROUTE_INCOMPLETE"}]
    with_prices = rows.assign(win_odds=1.01, place_odds_min=9.5, place_odds_max=20.1)
    np.testing.assert_array_equal(draw.apply(with_prices, sizes, baseline, coef), result)


def test_numeric_failure_reverts_to_v7_but_invalid_model_coefficients_are_an_error():
    rows = card("anomaly", 2, 1600)
    sizes = [4]
    baseline = np.tile([.25, .5, .75], (len(rows), 1))
    reports = []
    result = draw.apply(rows, sizes, baseline, np.full((3, 4), 1e20), on_fallback=reports.append)
    np.testing.assert_array_equal(result, baseline)
    assert reports == [{"anomaly": "DIRT_DRAW_ADJUSTMENT_UNAVAILABLE"}]

    with pytest.raises(draw.common.AutomationNotReady, match="STABLE_DIRT_DRAW_COEFFICIENTS_INVALID"):
        draw.apply(rows, sizes, baseline, np.full((3, 4), np.nan))


def test_load_requires_the_bound_v7_and_detects_artifact_changes(tmp_path):
    root = tmp_path.resolve()
    parent = draw.common.seal({"model": draw.serving.TURF_IDENTITY_MODEL}, "release_sha")
    parent_path = draw.serving.turf_identity_release_path(root)
    draw.common.write(parent_path, parent)
    release_path = draw.release_path(root)
    store = draw.ArtifactStore(release_path.parent)
    expected = np.zeros((3, 4))
    coefficients = store.write_json(
        "coefficients.json", {"features": list(draw.FEATURES), "coefficients": expected.tolist()}
    )
    evidence = store.write_json("evidence.json", {})
    release = draw.common.seal({
        "model": draw.MODEL, "recipe": draw.RULE, "track_code": draw.TRACK_CODE,
        "adjustment_share": draw.SHARE, "features": list(draw.FEATURES),
        "distance_metres_inclusive": list(draw.LIMITS), "target_market_prices_used": False,
        "turf_identity_release_sha": parent["release_sha"],
        "code_sha": draw.common.file_sha(draw.__file__),
        "files": {p.name: draw.common.file_sha(p) for p in (coefficients, evidence)},
    }, "release_sha")
    store.write_json(release_path.name, release)
    activation = {"model_version": draw.MODEL, "release_sha": release["release_sha"],
                  "turf_identity_release_sha": parent["release_sha"]}
    parent_active = {"model_version": draw.serving.TURF_IDENTITY_MODEL,
                     "release_sha": parent["release_sha"]}
    np.testing.assert_array_equal(draw.load(root, activation, parent_active), expected)

    with pytest.raises(draw.common.AutomationNotReady, match="STABLE_DIRT_DRAW_RELEASE_INVALID"):
        draw.load(root, activation, dict(parent_active, release_sha="0" * 64))
    coefficients.write_text("{}")
    with pytest.raises(draw.common.AutomationNotReady, match="STABLE_DIRT_DRAW_RELEASE_INVALID"):
        draw.load(root, activation, parent_active)
