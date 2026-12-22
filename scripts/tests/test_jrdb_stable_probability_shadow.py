import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_archive200 import stable_probability_shadow as shadow


def _production():
    now = dt.datetime(2026, 12, 5, 9, tzinfo=shadow.serving.JST)
    rows = [
        {
            "horse_id": f"2023{n:06d}",
            "horse_number": n,
            **dict(zip(shadow.serving.PROBABILITIES, (1 / 3, 2 / 3, 1), strict=True)),
        }
        for n in range(1, 4)
    ]
    return now, shadow.common.seal(
        {
            "schema_version": shadow.serving.SCHEMA,
            "model_version": shadow.serving.REFINED_MODEL,
            "release_sha": "1" * 64,
            "input_sha": "2" * 64,
            "race_id": "202605050101",
            "race_date": now.date().isoformat(),
            "input_as_of": now.isoformat(),
            "computed_at": now.isoformat(),
            "post_at": (now + dt.timedelta(hours=2)).isoformat(),
            "place_depth": None,
            "declared_count": 3,
            "horses": rows,
        },
        "forecast_sha",
    )


def test_candidate_capture_uses_proven_earlier_deadline_and_paired_input():
    now, production = _production()
    registry = {"registry_sha": "3" * 64}
    candidate = {
        "id": "4" * 64,
        "files": {
            "model.txt": {"sha256": "5" * 64},
            "inputs.json": {"sha256": "6" * 64},
        },
    }
    p = np.array([[0.5, 0.8, 1], [0.3, 0.7, 1], [0.2, 0.5, 1]])
    cutoff = now + dt.timedelta(hours=1)
    paired = shadow._entry(registry, production, candidate, p, now, cutoff, 1, 1800)
    assert paired["production"]["forecast_sha"] == production["forecast_sha"]
    assert shadow._keys(paired["candidate"]) == shadow._keys(production)
    assert paired["candidate"]["input_sha"] == production["input_sha"]
    assert paired["post_deadline"] == cutoff.isoformat()
    with pytest.raises(shadow.common.AutomationNotReady, match="SHADOW_OUTSIDE_WINDOW"):
        shadow._entry(registry, production, candidate, p, cutoff, cutoff, 1, 1800)


def test_lite_profiles_are_distinct_and_route_whole_races():
    rows = pd.DataFrame(
        {"track_code": [1, 1, 1, 2, 2, 2], "distance": [1400] * 3 + [1800] * 3}
    )
    masks = shadow.lite._masks(rows, np.array([3, 3]))
    np.testing.assert_array_equal(masks["turf_short"], [True, False])
    np.testing.assert_array_equal(masks["dirt"], [False, True])
    assert len({t["id"] for t in shadow.lite.proposals()}) == 240
