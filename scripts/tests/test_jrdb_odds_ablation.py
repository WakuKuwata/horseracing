import numpy as np
import pandas as pd
from horseracing_eval.baselines import harville_topk

from scripts.jrdb_archive200 import odds_ablation


def test_past_market_join_respects_cutoff_and_horse():
    rows = pd.DataFrame(
        {
            "race_date": ["2026-01-07", "2026-01-08", "2026-01-08", "2026-01-15"],
            "race_id": ["a", "b", "b", "c"],
            "horse_id": pd.array(["01", "01", "02", "01"], dtype="string"),
            "horse_number": [1, 1, 2, 1],
        }
    )
    history = pd.DataFrame(
        {
            "horse_id": ["01", "01"],
            "_effective_on": pd.to_datetime(["2026-01-08", "2026-01-16"]),
            "past_final_win_last": [0.1, 0.2],
        }
    )
    got = odds_ablation._join_history(rows, history).past_final_win_last
    np.testing.assert_allclose(got, [np.nan, 0.1, np.nan, 0.1], equal_nan=True)


def test_fast_marginals_match_existing_plackett_luce():
    probs = [0.01, 0.07, 0.17, 0.22, 0.53]
    p2, p3 = harville_topk(probs)
    result = odds_ablation.marginals(np.log(probs), np.array([len(probs)]))
    np.testing.assert_allclose(result, np.column_stack([probs, p2, p3]), atol=1e-12)


def test_current_race_final_prices_are_never_features():
    arms = odds_ablation.ABLATORS
    assert len(arms) == 26 and arms["none"] == []
    assert all(not (set(features) & set(odds_ablation.RAW_PRICES)) for features in arms.values())


def test_past_race_must_be_later_than_10am_to_use_its_10am_observation():
    rows = pd.DataFrame(
        {
            "race_date": ["2026-01-01"] * 2 + ["2026-01-08"] * 2,
            "race_id": ["a", "a", "b", "b"],
            "horse_id": ["01", "02", "01", "02"],
            "post_minutes": [585, 585, 780, 780],
            "odds10_win": [2.0, 3.0, 2.0, 3.0],
            "odds10_place": [1.5, 2.5, 1.5, 2.5],
            "final_win_odds": [1.5, 4.0, 1.5, 4.0],
            "final_place_odds_low": [1.2, 2.8, 1.2, 2.8],
            "abnormal_code": [0] * 4,
        }
    )
    result = odds_ablation._past_odds(rows)
    assert result.past_final_win_last.notna().all()
    assert result.past_morning_win_last.isna().tolist() == [True, True, False, False]
    assert result.past_win_move_last.isna().tolist() == [True, True, False, False]
