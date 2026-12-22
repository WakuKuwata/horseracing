import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_dirt_finish_margin_study as study


def test_soft_margin_supervision_keeps_one_winner_per_stage_mass():
    frame = pd.DataFrame(
        {
            "race_id": ["a"] * 5 + ["b"] * 5,
            "finish_order": [1, 2, 3, 4, 5] * 2,
            "distance": [1000] * 10,
            "training_finish_seconds": [
                55,
                55.05,
                55.9,
                56.3,
                57,
                58,
                58.03,
                58.05,
                58.1,
                58.2,
            ],
            "training_result_incident": [0] * 5 + [3, 0, 0, 0, 0],
        }
    )
    ranker = study.flat.refinement.rank
    _, counts, starts, stages = ranker._stage_layout(frame)
    values = study._targets(
        frame, counts, starts, stages, study.ARMS["small_soft_margin"]
    )
    for risk, p, _ in values:
        np.testing.assert_allclose(np.add.reduceat(p, starts), [1, 1])
        assert (p[~risk] == 0).all()
    np.testing.assert_array_equal(values[0][1][5:], [1, 0, 0, 0, 0])
    assert 0 < values[0][1][1] < values[0][1][0] < 1
    assert values[0][1][2] == 0
    paid = study._targets(frame, counts, starts, stages, study.ARMS["placing_margin"])
    for _, probabilities, _ in paid:
        np.testing.assert_allclose(np.add.reduceat(probabilities, starts), [1, 1])
