import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import morning_model


def test_top_three_objective_matches_finite_difference():
    rows = pd.DataFrame({"race_id": ["race"] * 4, "finish_order": [2, 1, 4, 3]})
    scores = np.array([-0.3, 0.4, 0.7, -0.2])
    ranks, objective = morning_model.top_three_objective(rows)
    gradient, hessian = objective(scores, _Dataset(ranks))

    def loss(x):
        return np.mean(
            [np.logaddexp.reduce(x[ranks >= k]) - x[ranks == k][0] for k in (1, 2, 3)]
        )

    h = 1e-4
    for j, perturbation in enumerate(np.eye(4) * h):
        before, center, after = (
            loss(scores - perturbation),
            loss(scores),
            loss(scores + perturbation),
        )
        assert np.isclose(gradient[j], (after - before) / (2 * h), atol=1e-7)
        assert np.isclose(hessian[j], (after + before - 2 * center) / h**2, atol=1e-6)


class _Dataset:
    def __init__(self, labels):
        self.labels = labels

    def get_label(self):
        return self.labels
