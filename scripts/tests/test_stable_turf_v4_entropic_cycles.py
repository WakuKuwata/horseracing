import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_turf_v4_entropic_cycles as turf


def test_race_entropy_derivative_matches_projected_finite_difference():
    rng = np.random.default_rng(87)
    cards = pd.DataFrame(
        {"race_id": ["a"] * 6 + ["b"] * 10, "field_size": [6] * 6 + [10] * 10}
    )
    uniform = np.arange(1, 4)[None, :] / cards.field_size.to_numpy()[:, None]
    cold = turf.v4.native.Field(cards, uniform)
    baseline = cold._balanced(0.25 * rng.normal(size=(len(cards), 4)))
    panel = turf.v4.native.Field(cards, baseline)
    direction = rng.normal(size=(len(cards), 4, 3)) / 4
    measured = turf._linear_response(panel, direction)
    scale = 0.0001
    numeric = np.stack(
        [
            (
                panel._balanced(scale * direction[:, :, i])
                - panel._balanced(-scale * direction[:, :, i])
            )
            / (2 * scale)
            for i in range(direction.shape[-1])
        ],
        axis=-1,
    )
    np.testing.assert_allclose(measured, numeric, atol=2e-8, rtol=0)
    np.testing.assert_allclose(
        np.add.reduceat(measured, panel.starts, axis=0), 0, atol=1e-11, rtol=0
    )


def test_turf_has_100_distinct_group_method_pairs():
    assert len(turf.ROUNDS) == len(set(turf.ROUNDS)) == 100
