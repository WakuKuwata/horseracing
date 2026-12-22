import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_accuracy_search as search


def test_historical_opposition_excludes_the_horse_and_waits_seven_days():
    races = []
    for day, finish in (
        ("2024-01-01", [1, 2, 3, 4]),
        ("2024-01-15", [4, 3, 2, 1]),
    ):
        races.extend(
            {
                "race_date": day,
                "race_id": day,
                "horse_id": horse,
                "finish_order": rank,
                "abnormal_code": 0,
            }
            for horse, rank in zip("ABCD", finish, strict=True)
        )
    history = pd.DataFrame(races)
    target = pd.DataFrame(
        {
            "race_date": ["2024-01-21", "2024-01-22"],
            "horse_id": ["A", "A"],
            "race_id": ["early", "late"],
        }
    )
    result = search._opposition(target, history)

    assert pd.isna(result.loc[0, "opp_adjusted_last"])
    assert np.isclose(result.loc[1, "opp_strength_last"], 1 / 3)
    assert np.isclose(result.loc[1, "opp_adjusted_last"], -1 / 6)


def test_stage_scores_can_change_the_best_place_horse_without_moving_win_chances():
    sizes = np.array([4])
    win = np.array([2.0, 0.5, 0.0, -0.5])
    second_third = np.array([-3.0, 4.0, 2.0, 0.0])
    shared = search.core._marginals((win, win, win), sizes, (1, 1, 1))
    separate = search.core._marginals(
        (win, second_third, second_third), sizes, (1, 1, 1)
    )

    np.testing.assert_array_equal(shared[:, 0], separate[:, 0])
    np.testing.assert_allclose(separate.sum(axis=0), [1, 2, 3])
    assert np.argmax(separate[:, 0]) != np.argmax(separate[:, 2])


def test_grid_does_not_count_duplicate_architectures_as_new_hypotheses():
    grid = search.proposals()
    assert len(grid) == len({trial["id"] for trial in grid}) == 192


def test_odds_ablations_do_not_reuse_incumbent_scores():
    assert search._stage_models("current_inputs", "second_only") == (
        None,
        "second",
        None,
    )
    for family in search.ODDS_ABLATIONS:
        assert search._stage_models(family, "second_only") == (
            "joint",
            "second",
            "joint",
        )
