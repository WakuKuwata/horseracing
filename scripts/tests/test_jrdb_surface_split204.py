import numpy as np
import pandas as pd

from scripts import jrdb_surface_split204 as S


def test_group_and_sire_effects_are_separate():
    rows = pd.DataFrame({
        "race_id": ["a"] * 3 + ["b"] * 2 + ["c"] * 2,
        "current204": [0.12, 0.18, 0.60, 0.52, 0.42, 0.28, 0.74],
        "won": [True, False, False, True, False, True, False],
        S.F.SWITCH: [True, True, False, False, False, True, False],
        S.F.SCORE: [0.09, -0.17, np.nan, np.nan, np.nan, 0.20, np.nan],
    })
    data = S.Field(rows, score_scale=0.1)
    alpha, beta = -0.2, 0.15
    group, sire, group_fallbacks, sire_fallbacks = data.adjusted(alpha, beta)
    assert group_fallbacks == sire_fallbacks == 0
    np.testing.assert_array_equal(group[3:5], rows.current204.to_numpy()[3:5])
    np.testing.assert_array_equal(sire[3:], group[3:])
    np.testing.assert_allclose(group[0] / group[1], 0.12 / 0.18)
    assert sire[0] > group[0] and sire[1] < group[1]
    np.testing.assert_array_equal(group[2:], sire[2:])
    np.testing.assert_allclose(sire[:2].sum(), group[:2].sum())
    np.testing.assert_allclose(data.sum(sire), data.total)
    for p in data.adjusted(0.0, 0.0)[:2]:
        np.testing.assert_array_equal(p, rows.current204)
