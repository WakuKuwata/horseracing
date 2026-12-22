import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_hurdle_pairwise_hybrid_study as study


def rows():
    records = []
    for race, depth in (("a", 2), ("b", 3)):
        for rank in (1, 2, 3, 4, 5):
            records.append(
                (
                    race,
                    float(rank) if rank < 5 else np.nan,
                    rank == 1,
                    rank <= 2,
                    rank <= 3,
                    rank <= depth,
                    True,
                )
            )
    return pd.DataFrame(
        records,
        columns=[
            "race_id",
            "finish_order",
            "win",
            "top2",
            "top3",
            "place",
            "place_training_eligible",
        ],
    )


def test_paid_pairs_follow_official_depth_and_preserve_complete_fields():
    left, right, weights = study._pairs(rows(), "paid")
    assert set(zip(left, right)) >= {(1, 2), (7, 8)}
    assert (6, 7) not in set(zip(left, right))
    assert np.all(left // 5 == right // 5)
    np.testing.assert_allclose(np.bincount(left // 5, weights=weights), [1, 1])
    _, finite_losers, _ = study._pairs(rows(), "completed")
    assert set(finite_losers).isdisjoint({4, 9})


def test_pair_objective_matches_finite_difference_and_conserves_gradient():
    contenders = rows()
    pairs = study._pairs(contenders, "full")
    left, right, weight = pairs
    scores = np.linspace(-2, 2, len(contenders))

    def loss(logits):
        return weight @ np.logaddexp(0, logits[right] - logits[left])

    g, hess = study._pair_derivatives(scores, pairs)
    epsilon = np.eye(len(contenders)) * 1e-5
    numerical = [
        (loss(scores + step) - loss(scores - step)) / (2e-5) for step in epsilon
    ]
    np.testing.assert_allclose(g, numerical, atol=1e-10)
    np.testing.assert_allclose(g.reshape(2, 5).sum(axis=1), 0, atol=1e-12)
    assert (hess > 0).all()
