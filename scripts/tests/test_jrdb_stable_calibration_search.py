import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_calibration_search as search


def _batch():
    sizes = np.array([5, 8, 5, 8])
    ranks = np.concatenate([np.arange(1, n + 1) for n in sizes])
    race = np.repeat(np.arange(len(sizes)), sizes)
    rows = pd.DataFrame({
        "race_id": race.astype(str), "track_code": 1 + race % 2,
        "distance": 1400 + 400 * race, "age": 2 + race % 2,
        "field_size": np.repeat(sizes, sizes), "previous_days_ago": 30,
        "form_first3f_frac_last": .2, "ref_win": -.16 * ranks,
        "joken_code": np.where(race == 0, "A1", "A2"),
        "finish_order": ranks, "win": ranks == 1, "top2": ranks <= 2, "top3": ranks <= 3,
    })
    raw = -.25 * ranks + np.linspace(-.02, .02, len(rows))
    alternative = search.refine._marginals(.9 * raw, sizes, [1., 1., 1.])
    return search.Batch(rows, raw, [.8, 1.0, 1.2], alternative, alternative)


def test_late_calibration_at_incumbent_reference_setting_preserves_win_probabilities():
    batch = _batch()
    recipe = {"method": "late_only", "regime": "field", "reference_coefficient": search.BASE_OFFSET}
    fit = search._fit(recipe, batch)
    assert fit["slopes"]["global"][0] == 1
    output = search._predict(recipe, fit, batch)
    assert np.array_equal(output[:, 0], batch.base()[:, 0])
    assert np.any(output[:, 1:] != batch.base()[:, 1:])


def test_race_shared_calibration_and_mixing_preserve_probability_order_and_totals(monkeypatch):
    monkeypatch.setattr(search, "MIN_RACES", 1)
    batch = _batch()
    recipe = {"method": "stage_blend_place", "regime": "surface_distance", "reference_coefficient": .35}
    fit = search._fit(recipe, batch)
    assert set(fit["slopes"]) - {"global"} == set(batch.groups["surface_distance"])
    assert set(fit["weights"]) == set(fit["slopes"])
    prediction = search._predict(recipe, fit, batch)
    assert np.isfinite(prediction).all() and ((0 <= prediction) & (prediction <= 1)).all()
    assert (np.diff(prediction, axis=1) >= 0).all()
    starts = np.r_[0, batch.sizes.cumsum()[:-1]]
    assert np.allclose(np.add.reduceat(prediction, starts, axis=0), [1, 2, 3])


def test_full_grid_has_300_distinct_calibrations():
    trials = search._recipes()
    assert len(trials) == len({trial["id"] for trial in trials}) == 300
