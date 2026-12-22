import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import ability_ablation as ability


def test_human_rates_use_complete_days_and_seven_day_lag():
    prediction_day = pd.Timestamp("2026-04-01")
    offsets = [366, 365, 91, 90, 7, 6, 0]
    facts = pd.DataFrame(
        {
            "race_date": [(prediction_day - pd.Timedelta(days=n)).date().isoformat() for n in offsets],
            "jockey_id": ["j"] * 7,
            "horse_id": list("ABCDEFG"),
            "win": [True, True, False, False, True, True, True],
            "top2": [True, True, False, True, True, True, True],
            "top3": [True] * 7,
        }
    )
    target = pd.DataFrame({"race_date": ["2026-04-01"] * 2, "jockey_id": ["j", "new"]})
    out = ability.attach_humans(target, {"jockey": ability.human_history(facts, "jockey")})
    assert out.jockey_90d_starts.tolist() == [2, 0]
    assert out.jockey_365d_starts.tolist() == [4, 0]
    np.testing.assert_allclose(out.jockey_90d_win_rate, [0.5, np.nan], equal_nan=True)
    np.testing.assert_allclose(out.jockey_365d_win_rate, [0.5, np.nan], equal_nan=True)


def test_form_asof_excludes_later_and_other_surface_results():
    target = pd.DataFrame(
        {"race_date": ["2026-04-01"], "horse_id": ["h"], "track_code": [1], "distance": [1600]}
    )
    days = pd.to_datetime(["2026-03-31", "2026-04-01", "2026-04-02"])
    overall = pd.DataFrame(
        {"effective_on": days, "horse_id": ["h"] * 3, "prior_surface": [1, 2, 1],
         "prior_distance": [1600, 1800, 2000]}
    )
    specific = pd.DataFrame(
        {"effective_on": days, "horse_id": ["h"] * 3, "track_code": [1, 2, 1],
         "form_surface_top3_mean3": [1.0, 0.0, 0.5]}
    )
    got = ability.attach_form(target, overall, specific).iloc[0]
    assert got.form_last_distance_gap == 200
    assert got.form_last_same_surface == 0
    assert got.form_surface_top3_mean3 == 1.0
