import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_specialist_search as study


def test_pair_loss_matches_finite_difference_and_keeps_races_separate():
    counts = np.array([3, 2])
    starts = np.array([0, 3])
    first = np.array([False, True, False, True, False])
    scores = np.array([-0.2, 1.1, 0.4, -1.3, 0.9])

    def loss(s):
        return np.logaddexp(0, s[[0, 2]] - s[1]).mean() + np.logaddexp(0, s[4] - s[3])

    grad, hess = study._pair_components(scores, first, counts, starts)
    eps = 1e-6
    diff = np.array(
        [
            (loss(scores + eps * e) - loss(scores - eps * e)) / (2 * eps)
            for e in np.eye(len(scores))
        ]
    )
    np.testing.assert_allclose(grad, diff, atol=1e-9)
    np.testing.assert_allclose(np.add.reduceat(grad, starts), 0, atol=1e-12)
    assert np.all(hess > 0)


def test_specialist_restores_incumbent_outside_route_without_breaking_race_totals():
    sizes = np.array([3, 3])
    score = np.array([1, 0, -1, -0.5, 1, 0.5])
    base = study.core._marginals([score] * 3, sizes, (1, 1, 1))
    specialist = study.core._marginals([-score] * 3, sizes, (1, 1, 1))
    actual = study._mix(base, specialist, np.array([False, True]), sizes, 0.25)

    np.testing.assert_array_equal(actual[:3], base[:3])
    np.testing.assert_allclose(actual[3:], 0.75 * base[3:] + 0.25 * specialist[3:])
    np.testing.assert_allclose(np.add.reduceat(actual, [0, 3]), [[1, 2, 3], [1, 2, 3]])
    assert np.all(np.diff(actual, axis=1) >= 0)


def test_lightly_raced_group_remains_distinct_from_debut():
    book = pd.DataFrame(
        {
            "joken_code": ["A1"] * 3 + ["A2"] * 3,
            "exp_starts": [None, 1, 2, 0, 1, 2],
            "age": [2] * 6,
            "track_code": [1] * 6,
            "distance": [1600] * 6,
            "exp_distance_delta": [0] * 6,
            "exp_surface_changed": [0] * 6,
        }
    )
    gates = study._gates(book, np.array([3, 3]))
    assert gates["debut"].tolist() == [True, False]
    assert gates["lightly_raced"].tolist() == [False, True]
    assert len(study.proposals()) == 224


def test_surface_change_compares_codes_numerically_after_a_lagged_join():
    form = pd.DataFrame(
        {
            "race_date": ["2024-01-01"],
            "race_id": ["202405010101"],
            "horse_id": ["A"],
            "track_code": [1],
            "distance": [1600],
            "abnormal_code": [0],
            "win": [True],
            "top3": [True],
        }
    )
    query = pd.DataFrame(
        {
            "race_date": ["2024-01-07", "2024-01-08", "2024-01-08"],
            "race_id": ["202405010102", "202405010202", "202405010203"],
            "horse_id": ["A"] * 3,
            "track_code": [1, 1, 2],
            "distance": [1600] * 3,
            "venue_code": ["05"] * 3,
            "idm": [30] * 3,
        }
    )
    actual = study._prior_experience(query, form)
    np.testing.assert_allclose(actual.exp_surface_changed, [np.nan, 0, 1])
    np.testing.assert_allclose(actual.exp_surface_starts, [np.nan, 1, 0])
