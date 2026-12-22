import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_purchase_factorial as testbed


def test_temperature_adjustment_keeps_a_coherent_race_distribution():
    frame = pd.DataFrame({"race_id": ["A"] * 4, testbed.WIN: [0.45, 0.25, 0.2, 0.1]})
    values = testbed._correct(
        frame, (0.8, 1.0, 1.2), {"mode": "global", "global_scale": 0.85, "groups": {}}
    )
    np.testing.assert_allclose(values.sum(axis=0), [1.0, 2.0, 3.0])
    assert np.all(np.diff(values, axis=1) >= 0)
    assert values[0, 0] < 0.45 and values[3, 0] > 0.1
    assert values[:, 0].argsort()[::-1].tolist() == [0, 1, 2, 3]


def test_payout_ratio_uses_only_non_refunded_winners():
    frame = pd.DataFrame(
        {
            "quoted": [5.0, 10.0, 40.0, 100.0],
            "paid_yen": [400, 1200, 0, 100],
            "refund": [False, False, False, True],
        }
    )
    fit = testbed._fit_payout(frame, "global_ratio")
    assert fit["hits_fitted"] == 2
    assert fit["global_ratio"] == 1.0


def test_thresholds_keep_the_current_regular_and_longshot_policy():
    frame = pd.DataFrame({"rank": [1, 1, 10, 10]})
    probabilities = np.array([0.1, 0.1, 0.1, 0.1])
    odds = np.array([12.0, 12.1, 14.0, 14.1])
    assert testbed._mask(frame, probabilities, odds).tolist() == [
        False,
        True,
        False,
        True,
    ]
