import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_archive200 import stable_turf_goal_cycles as study
from scripts.jrdb_archive200 import stable_turf_transport_production_training as rollout


def _cards():
    return pd.DataFrame(
        {
            "race_id": ["a"] * 3 + ["b"] * 5,
            "field_size": [3] * 3 + [5] * 5,
            "distance": [2200] * 3 + [1200] * 5,
            "course_surface_count": [0, 1, 3, 7, 3, 2, 4, 1],
            "course_surface_finish": [0.4, 0.5, 0.2, 0.5, 0.3, 0.6, 0.4, 0.5],
            "band_surface_finish": [0.2, np.nan, 0.1, 0.2, 0.4, 0.1, 0.4, 0.6],
            "form_last_distance_gap": [0, 100, 500, 150, 300, 350, 100, 50],
            "form_time_gap_km_mean3": [0.3, 0.6, 0.2, 0.3, 0.5, 0.8, 0.9, 0.1],
        }
    )


def test_cumulative_probability_transport_conserves_each_slot():
    card = _cards()
    layout = rollout._layout(card)
    base = np.array([[1 / n, 2 / n, 3 / n] for n in card.field_size])
    all_observed = card.fillna(0.3)
    indicators = study.HYPOTHESES["course_and_distance"]
    first = study._feature(card, layout, "course_and_distance", base, indicators)[1]
    second = study._feature(
        all_observed, layout, "course_and_distance", base, indicators
    )[1]
    assert first.shape == second.shape
    basis = study._swaps(layout, base, first)
    np.testing.assert_allclose(
        np.add.reduceat(basis, layout.starts, axis=0), 0, atol=1e-15
    )
    weight = np.linspace(-0.6, 0.3, basis.shape[-1])
    weight *= study.L1_LIMIT / np.abs(weight).sum()
    layer = {
        "hypothesis": "course_and_distance",
        "missing_indicators": indicators,
        "feature_family": 1,
        "weights": weight,
        "share": 1,
    }
    result = rollout._apply(card, base, [layer])
    assert (np.diff(result, axis=1) >= 0).all()
    np.testing.assert_allclose(
        np.add.reduceat(result, layout.starts, axis=0), [[1, 2, 3], [1, 2, 3]]
    )
    np.testing.assert_array_equal(result[:3, 2], 1.0)
    with pytest.raises(ValueError, match="INCOMPLETE_FIELD"):
        rollout._apply(card.iloc[:-1], base[:-1], [layer])
