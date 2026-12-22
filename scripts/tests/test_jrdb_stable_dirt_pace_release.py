import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_archive200 import stable_dirt_draw_release as draw
from scripts.jrdb_archive200 import stable_dirt_pace_release as pace


def card(race_id, track=2, distance=1600):
    return pd.DataFrame({
        "race_id": [race_id] * 4,
        "track_code": [track] * 4,
        "distance": [distance] * 4,
        "frame": [1, 2, 3, 4],
        "carried_weight": [55.0, 56.5, 57.0, 56.0],
        "age": [3, 4, 5, 5],
        "form_early_pos_frac_mean3": [.25, .1, .9, np.nan],
        "form_finish_gain_frac_mean3": [.10, -.2, .3, np.nan],
        "form_first3f_frac_last": [.15, .2, .9, np.nan],
        "form_last3f_frac_last": [.9, .3, .1, np.nan],
    })


def sample_coefficients():
    coef = np.zeros((len(pace.FEATURES), 4))
    coef[7:, :] = [[.15, -.1, .1, -.2], [.2, .04, -.1, 0], [-.2, -.25, .16, 0]]
    return coef


def test_only_middle_distance_dirt_is_adjusted_and_live_prices_never_enter_projection():
    bad_card = card("bad-card")
    bad_card.loc[0, "frame"] = np.nan
    bad_form = card("bad-form")
    bad_form.loc[0, "form_first3f_frac_last"] = np.inf
    bad_route = card("bad-route")
    bad_route.loc[1, "track_code"] = 1
    rows = pd.concat([
        card("low", distance=1401), card("high", distance=1800),
        card("short", distance=1400), card("long", distance=1801),
        card("turf", track=1), card("obstacle", track=3), bad_card, bad_form, bad_route,
    ], ignore_index=True)
    incumbent = np.tile([.25, .50, .75], (len(rows), 1))
    sizes = np.full(9, 4)
    reports = []
    result = pace.apply(rows, sizes, incumbent, sample_coefficients(), on_fallback=reports.append)
    for field in (result[:4], result[4:8]):
        assert not np.array_equal(field, incumbent[:4])
        np.testing.assert_allclose(field.sum(axis=0), [1, 2, 3], rtol=0, atol=1e-12)
        assert (np.diff(field, axis=1) >= 0).all()
    np.testing.assert_array_equal(result[8:], incumbent[8:])
    assert reports == [{
        "bad-card": "DIRT_PACE_INPUT_INCOMPLETE", "bad-form": "DIRT_PACE_INPUT_INCOMPLETE",
        "bad-route": "DIRT_PACE_ROUTE_INCOMPLETE",
    }]
    quoted = rows.assign(win_odds=1.01, place_odds_min=1.001, place_odds_max=999.9)
    np.testing.assert_array_equal(pace.apply(quoted, sizes, incumbent, sample_coefficients()), result)


def test_structural_and_numerical_missing_data_hold_v8_for_the_field():
    incumbent = np.tile([.25, .5, .75], (4, 1))
    rows = card("missing-schema")
    reports = []
    no_schema = rows.drop(columns=["form_finish_gain_frac_mean3"])
    final = pace.apply(no_schema, [4], incumbent, sample_coefficients(), on_fallback=reports.append)
    np.testing.assert_array_equal(final, incumbent)
    assert reports.pop() == {"missing-schema": "DIRT_PACE_INPUT_INCOMPLETE"}
    final = pace.apply(rows, [4], incumbent, sample_coefficients() * 1e20, on_fallback=reports.append)
    np.testing.assert_array_equal(final, incumbent)
    assert reports.pop() == {"missing-schema": "DIRT_PACE_ADJUSTMENT_UNAVAILABLE"}
    with pytest.raises(pace.common.AutomationNotReady, match="STABLE_DIRT_PACE_COEFFICIENTS_INVALID"):
        pace.apply(rows, [4], incumbent, np.full((10, 4), np.nan))
    with pytest.raises(pace.common.AutomationNotReady, match="STABLE_DIRT_PACE_BASELINE_INVALID"):
        pace.apply(rows, [4], incumbent * .95, sample_coefficients())


def test_load_requires_bound_v8_and_detects_tampering(tmp_path):
    root = tmp_path.resolve()
    parent = pace.common.seal({"model": draw.MODEL}, "release_sha")
    pace.common.write(draw.release_path(root), parent)
    store = pace.ArtifactStore(pace.release_path(root).parent)
    expected = sample_coefficients()
    coefficients = store.write_json(
        "coefficients.json", {"features": list(pace.FEATURES), "coefficients": expected.tolist()}
    )
    evidence = store.write_json("evidence.json", {})
    release = pace.common.seal({
        "model": pace.MODEL, "recipe": pace.RULE, "track_code": pace.TRACK_CODE, "adjustment_share": pace.SHARE,
        "features": list(pace.FEATURES), "raw_features": list(pace.RAW_FEATURES),
        "distance_metres_inclusive": list(pace.LIMITS), "target_market_prices_used": False,
        "dirt_draw_release_sha": parent["release_sha"], "code_sha": pace.common.file_sha(pace.__file__),
        "runtime_pins": pace._runtime_pins(),
        "files": {file.name: pace.common.file_sha(file) for file in (coefficients, evidence)},
    }, "release_sha")
    store.write_json("manifest.json", release)
    active = {"model_version": pace.MODEL, "release_sha": release["release_sha"],
              "dirt_draw_release_sha": parent["release_sha"]}
    parent_active = {"model_version": draw.MODEL, "release_sha": parent["release_sha"]}
    np.testing.assert_array_equal(pace.load(root, active, parent_active), expected)
    with pytest.raises(pace.common.AutomationNotReady, match="STABLE_DIRT_PACE_RELEASE_INVALID"):
        pace.load(root, active, dict(parent_active, release_sha="0" * 64))
    coefficients.write_text("{}")
    with pytest.raises(pace.common.AutomationNotReady, match="STABLE_DIRT_PACE_RELEASE_INVALID"):
        pace.load(root, active, parent_active)
