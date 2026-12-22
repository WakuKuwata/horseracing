import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_hurdle_three_year_form_features as form


def test_history_foreign_horse_and_not_yet_available_results_are_masked():
    x = pd.DataFrame(
        {
            "horse_id": ["a", "a", "b"],
            "race_date": ["2026-01-02", "2026-01-08", "2026-01-01"],
            "race_id": ["r2", "r3", "r1"],
        }
    )
    ledger = form.Ledger(x, "horse_id")
    identities = pd.Series(["a", "a", "none"])
    dates = form._days(["2026-01-09", "2026-01-15", "2026-01-15"])
    positions, elapsed, known = ledger.previous(identities, dates, 3)
    assert known.tolist() == [
        [True, False, False],
        [True, True, False],
        [False, False, False],
    ]
    assert ledger.rows.race_id.iloc[positions[0, 0]] == "r2"
    np.testing.assert_array_equal(elapsed[known], [7, 7, 13])


def test_opponent_followup_only_counts_results_seen_by_cutoff():
    query = pd.DataFrame({"race_id": ["test", "test2"]})
    dates = np.array([30, 31])
    indices = np.array([[0], [0]])
    ages = np.array([[20], [21]])
    valid = np.array([[True], [True]])
    opponents = np.array([[0, 1], [0, 1]])
    next_seen = np.array([8, 24])
    relative_rank = np.array([0.4, 0.9])
    strength, beaten, ahead, net, support = form._opponents(
        query,
        dates,
        indices,
        ages,
        valid,
        opponents,
        next_seen,
        relative_rank,
        relative_rank,
    )
    assert strength[0] == beaten[0] == ahead[0] == support[0] == 0
    assert strength[1] > 0 and ahead[1] > 0 and net[1] < 0 and support[1] > 0
