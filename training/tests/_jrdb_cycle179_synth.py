"""Invented research observations. No member records or network access."""

from __future__ import annotations

import pandas as pd


def base_rows(day="2026-11-08"):
    return pd.DataFrame(
        [
            {
                "race_id": "202605050201",
                "horse_id": "2020000001",
                "horse_number": 1,
                "race_date": day,
                "days_since_last": 70.0,
            },
            {
                "race_id": "202605050201",
                "horse_id": "2020000002",
                "horse_number": 2,
                "race_date": day,
                "days_since_last": float("nan"),
            },
        ]
    )


def observation(
    kind="KYI",
    *,
    horse_id="2020000001",
    horse_number=1,
    race_id="202605050201",
    race_date="2026-11-08",
    **values,
):
    return {
        "kind": kind,
        "race_id": race_id,
        "horse_id": horse_id,
        "horse_number": horse_number,
        "race_date": race_date,
        "observation_id": f"{kind}-{race_id}-{horse_number}",
        "evidence_class": "ORIGINAL_OBSERVED",
        "observed_at": "2026-11-07T11:00:00Z",
        "ready_at": "2026-11-07T11:01:00Z",
        "assumed_available_at": "2026-11-07T14:59:59Z",
        "validated_values": values,
    }
