from datetime import date, timedelta

import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_dirt_context_features as context


def _projection_inputs():
    day = date(2025, 3, 1)
    race = "202506020201"
    records = []
    for stamp, number in ((day - timedelta(days=35), 1), (day - timedelta(days=7), 2)):
        for horse in range(1, 7):
            records.append(
                {
                    "race_date": stamp.isoformat(),
                    "race_id": f"20250601010{number}",
                    "horse_id": f"2021{horse:06d}",
                    "horse_number": horse,
                    "distance": 1200,
                    "track_code": 2,
                    "abnormal_code": 0,
                    "finish_order": horse,
                    "finish_time": 71 + 0.3 * horse,
                    "first_3f": 34 + 0.3 * horse,
                    "last_3f": 37 + 0.15 * horse,
                    "corner_1": horse,
                    "corner_2": horse,
                    "jockey_id": f"jrdb:jockey:{horse:05d}",
                    "trainer_id": f"jrdb:trainer:{horse:05d}",
                }
            )
    form = pd.DataFrame(records)
    current = form.iloc[-6:].loc[
        :, context.KEYS + ["distance", "jockey_id", "trainer_id"]
    ]
    current = current.assign(
        race_date=day.isoformat(),
        race_id=race,
        form_early_pos_frac_last=np.linspace(0.2, 0.8, 6),
        form_first3f_frac_mean3=np.linspace(0.1, 0.9, 6),
        form_last3f_frac_mean3=0.5,
        early_fast_share=0.5,
        workout_relative_finish=0.0,
        carried_weight=55,
    )
    return current, form


def test_dirt_context_has_a_hard_outcome_cutoff_and_ignores_today_prices():
    card, prior = _projection_inputs()
    future = prior.iloc[-6:].assign(
        race_date="2025-02-23", race_id="202506010303", finish_order=[6, 5, 4, 3, 2, 1]
    )
    expected = context.project(card, prior)
    pd.testing.assert_frame_equal(
        expected,
        context.project(card, pd.concat([prior, future], ignore_index=True)),
        rtol=0,
        atol=1e-12,
    )
    pd.testing.assert_frame_equal(
        expected,
        context.project(card.assign(win_odds=100.0, place_low=10.0), prior),
        check_exact=True,
    )


def test_dirt_context_does_not_infer_a_leader_gap_from_a_single_runner():
    card, prior = _projection_inputs()
    card = card.assign(
        form_early_pos_frac_last=[0.1, *([np.nan] * 5)], form_first3f_frac_mean3=np.nan
    )
    result = context.project(card, prior)
    assert result.pace_leader_gap.isna().all()
    assert result.front_advantage.isna().all()
