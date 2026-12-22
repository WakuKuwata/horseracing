from itertools import permutations

import numpy as np

from scripts.jrdb_archive200 import stable_dirt_repaired_retrain as study


def test_stage_marginals_match_ordered_finish_enumeration():
    weights = np.array(
        [
            [4.0, 1.0, 2.0],
            [1.0, 3.0, 1.5],
            [3.0, 2.0, 4.0],
            [2.0, 1.5, 2.0],
            [1.0, 1.5, 3.0],
        ]
    )
    expected = np.zeros_like(weights)
    for order in permutations(range(len(weights)), 3):
        probability = 1.0
        survivors = list(range(len(weights)))
        for depth, runner in enumerate(order):
            probability *= weights[runner, depth] / weights[survivors, depth].sum()
            survivors.remove(runner)
        for depth, runner in enumerate(order):
            expected[runner, depth:] += probability
    actual = study._stage_marginals(np.log(weights), np.array([len(weights)]))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)
