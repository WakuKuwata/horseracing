"""Exercise obstacle IDM's race-level fallback and probability contract."""

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_archive200 import stable_obstacle_idm_release as release


def example_fields():
    rows = pd.DataFrame({
        "race_date": ["2026-12-05"] * 6,
        "race_id": ["first"] * 3 + ["second"] * 3,
        "horse_id": list("abcdef"),
        "horse_number": [1, 2, 3] * 2,
        "field_size": [3] * 6,
        "jump_starts": [1, 3, 2] * 2,
    })
    original = np.array([[.58, .86, 1.], [.30, .68, 1.], [.12, .46, 1.]] * 2)
    experience = np.zeros((5, 4))
    idm = np.zeros((6, 4))
    idm[0, 0] = .4
    return rows, original, experience, idm


def test_obstacle_missing_idm_falls_back_for_one_race_only():
    rows, original, experience, idm = example_fields()
    p, fallback = release.apply(rows, original, [12, 14, pd.NA, 12, 14, 16], experience, idm)
    assert fallback == {"first": "OBSTACLE_IDM_UNAVAILABLE"}
    np.testing.assert_array_equal(p[:3], original[:3])
    assert not np.array_equal(p[3:], original[3:])
    assert (np.diff(p, axis=1) >= 0).all()
    np.testing.assert_allclose(p[3:].sum(axis=0), [1, 2, 3], atol=1e-9, rtol=0)


def test_obstacle_invalid_rank_transport_returns_exact_parent_forecast():
    rows, original, experience, idm = example_fields()
    idm[0, 0] = 10000
    p, fallback = release.apply(rows, original, [12, 14, 16, 14, 14, 14], experience, idm)
    assert fallback == {"first": "OBSTACLE_IDM_ADJUSTMENT_INVALID"}
    np.testing.assert_array_equal(p[:3], original[:3])
    np.testing.assert_allclose(p[3:], original[3:], atol=1e-12, rtol=0)


def test_obstacle_nonfinite_coefficients_are_not_an_input_fallback():
    rows, original, experience, idm = example_fields()
    idm[0, 0] = np.inf
    with pytest.raises(release.common.AutomationNotReady, match="OBSTACLE_IDM_COEFFICIENT_CONTRACT"):
        release.apply(rows, original, [12, 14, 16] * 2, experience, idm)
