import pandas as pd

from scripts.jrdb_archive200 import long_dataset


def test_post_sale_exclusion_does_not_reclassify_third_place():
    field = pd.DataFrame(
        {
            "horse_number": range(1, 9),
            "result_status": ["finished"] * 7 + ["excluded"],
            "finish_order": [*range(1, 8), None],
        }
    )

    outcomes, reason = long_dataset._label_place(field, ((1, 110), (2, 130), (3, 150)))

    assert reason == "HJC_PLACE_CONFIRMED"
    assert outcomes == {
        1: True,
        2: True,
        3: True,
        4: False,
        5: False,
        6: False,
        7: False,
    }


def test_hjc_must_match_placing_and_absence_does_not_create_negative_labels():
    field = pd.DataFrame(
        {
            "horse_number": range(1, 9),
            "result_status": ["finished"] * 8,
            "finish_order": range(1, 9),
        }
    )

    assert long_dataset._label_place(field, None) == ({}, "NO_PLACE_PAYOUT_CONFIRMED")
    assert long_dataset._label_place(field, ((1, 110), (2, 130))) == (
        {},
        "HJC_PLACE_RESULT_MISMATCH",
    )


def test_kijun_prices_and_outcomes_are_outside_baseline_features():
    assert {"kijun_odds", "kijun_place_odds", "sogo_index"} <= set(
        long_dataset._COMPARISON_DTYPES
    )
    assert (
        not {
            "win",
            "top2",
            "top3",
            "place",
            "finish_order",
            "kijun_odds",
            "kijun_place_odds",
            "sogo_index",
        }
        & long_dataset._BASE_DTYPES.keys()
    )
