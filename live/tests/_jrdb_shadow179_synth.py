"""Publicly invented two-horse decision record for isolated research tests."""

import pandas as pd


def base_rows():
    return pd.DataFrame(
        {
            "race_id": ["202605050101"] * 2,
            "horse_id": ["2021100001", "2021100002"],
            "horse_number": [1, 2],
            "race_date": ["2026-11-08"] * 2,
            "year": [2026] * 2,
            "odds": [2.0, 3.0],
            "popularity": [1.0, 2.0],
        }
    )


def quote():
    from horseracing_live.near_post import frame_sha256

    return {
        "decision_quote_id": "fake-quote",
        "race_id": "202605050101",
        "race_date": "2026-11-08",
        "captured_at": "2026-11-08T01:57:00Z",
        "official_at": "2026-11-08T01:56:00Z",
        "post_time": "2026-11-08T02:00:00Z",
        "ensemble_version": "mev-ens15-jrdb-v5",
        "features_sha256": frame_sha256(base_rows()),
        "field": [
            {"horse_id": "2021100001", "horse_number": 1, "win_odds": 2.0, "popularity": 1},
            {"horse_id": "2021100002", "horse_number": 2, "win_odds": 3.0, "popularity": 2},
        ],
        "pred": [{"horse_number": 1, "p_ens": 0.6}, {"horse_number": 2, "p_ens": 0.4}],
    }
