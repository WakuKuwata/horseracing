import datetime as dt

import pandas as pd

from horseracing_training.jrdb_feature_cycle179.shadow_io import settle_records
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore


def test_settlement_keeps_decision_price_deadheat_and_missing_days(tmp_path):
    candidate = {
        "candidate_id": "synthetic",
        "horizon_dates": [
            (dt.date(2026, 11, 8) + dt.timedelta(days=i)).isoformat() for i in range(12)
        ],
    }
    predictions = [
        {"horse_id": str(i), "horse_number": i, "p_raw": 0.6, "odds": 3.0, "ev": 1.8}
        for i in (1, 2)
    ]
    record = {
        "race_id": "202605010101",
        "race_date": "2026-11-08",
        "eligible": True,
        "post_time": "2026-11-08T01:00:00Z",
        "predictions": {name: predictions for name in ("v5", "b179", "candidate")},
    }
    results = pd.DataFrame(
        [
            {
                "race_id": record["race_id"],
                "horse_id": str(i),
                "horse_number": i,
                "entry_status": "started",
                "won": 1,
                "complete_results": True,
                "official_payout_yen": 150,
                "odds": 99.0,
            }
            for i in (1, 2)
        ]
    )
    report = settle_records(
        candidate, [record], results, store=ArtifactStore(tmp_path), now="2026-11-20T00:00:00Z"
    )
    assert report["status"] == "INSUFFICIENT"
    assert len(report["horizon"]["days"]) == 12
    assert report["economics"]["candidate"]["stake"] == 200
    assert report["economics"]["candidate"]["payout"] == 300
    assert report["quality"]["candidate"]["n_nll_races"] == 0
    assert report["formal_display_eligibility"] is False


def test_unpublished_official_payout_is_excluded_from_economics(tmp_path):
    candidate = {
        "candidate_id": "synthetic",
        "horizon_dates": [
            (dt.date(2026, 11, 8) + dt.timedelta(days=i)).isoformat() for i in range(12)
        ],
    }
    report = settle_records(
        candidate, [], pd.DataFrame(), store=ArtifactStore(tmp_path), now="2026-11-10T00:00:00Z"
    )
    assert report["status"] == "PENDING_HORIZON"
    assert report["economics"]["candidate"]["roi"] is None
