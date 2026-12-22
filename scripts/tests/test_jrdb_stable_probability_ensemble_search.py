import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_probability_ensemble_search as study


def test_distance_mix_applies_one_weight_to_the_entire_field():
    sizes = np.array([3, 3, 3])
    p = np.linspace(-2.0, 2.0, sizes.sum())
    base = study.c._marginals([p] * 3, sizes, (1, 1, 1))
    candidate = study.c._marginals([-p] * 3, sizes, (1, 1, 1))
    masks = dict(zip(study.BANDS, np.eye(3, dtype=bool), strict=True))
    alternate, _ = study._alternate(
        {"old": base, "new": candidate}, masks, "old", sizes, ("new", "old", "new")
    )
    blend = study.s._mix(base, alternate, np.array([True, False, False]), sizes, 0.25)
    np.testing.assert_allclose(blend[:3], 0.75 * base[:3] + 0.25 * candidate[:3])
    np.testing.assert_array_equal(blend[3:], base[3:])
    study._probability_contract(blend, sizes)


def test_gate_uses_zero_gap_for_tied_favorites_and_preserves_missing_form():
    sizes = np.array([3, 3])
    current = np.array([0.4, 0.4, 0.2, 0.7, 0.2, 0.1])
    rows = pd.DataFrame(
        {
            "previous_days_ago": [None, 15, None, 10, 8, 6],
            "joken_code": ["A1"] * 3 + ["A2"] * 3,
        }
    )
    checks = study._layout(rows, sizes, current[:, None])
    assert checks["close_favorite"].tolist() == [True, False]
    assert checks["clear_favorite"].tolist() == [False, True]
    assert checks["limited_history"].tolist() == [True, False]


def test_compact_scoring_honors_official_two_place_depth():
    native = np.array([[0.5, 0.75, 1.0], [0.3, 0.75, 1.0], [0.2, 0.50, 1.0]])
    label = (
        np.array([3]),
        np.array([True, False, False]),
        np.array([True, False, True]),
        np.array([True, False, True]),
        np.arange(3),
        np.ones(3, dtype=int),
    )
    got = study.a._summarize(study._metrics(native, label))
    expected = (0.25**2 + 0.75**2 + 0.50**2) / 3
    np.testing.assert_allclose(got["place_brier"], expected)
    np.testing.assert_allclose(got["top2_brier"], expected)
