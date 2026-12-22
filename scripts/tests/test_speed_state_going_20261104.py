import datetime as dt
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/speed_state_20261104/going_export.py"
)
spec = importlib.util.spec_from_file_location("speed_going_test", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def fixture():
    expected = pd.DataFrame(
        {
            "race_id": pd.Series([f"r{x:02}" for x in range(40)], dtype="string"),
            "race_date": pd.Series(
                [pd.Timestamp("2026-07-01")] * 40, dtype="datetime64[ms]"
            ),
            "venue_code": pd.Series(["01"] * 40, dtype="string"),
            "distance": [3000] * 40,
            "track_type": ["障"] * 40,
        }
    )
    actual = expected.copy()
    actual["race_date"] = [dt.date(2026, 7, 1)] * 40
    actual["venue_code"] = actual.venue_code.astype(object)
    actual["going"] = "良"
    return actual, expected


def test_same_metadata_across_sql_date_and_arrow_ms_and_string_types():
    actual, expected = fixture()
    assert len(M.validate(actual, expected)) == 40


@pytest.mark.parametrize(
    "column,value",
    [
        ("race_date", dt.date(2026, 7, 2)),
        ("distance", 3010),
        ("venue_code", "02"),
        ("going", "Unknown"),
    ],
)
def test_metadata_drift_or_unknown_going_rejected(column, value):
    actual, expected = fixture()
    actual.loc[0, column] = value
    with pytest.raises(ValueError):
        M.validate(actual, expected)
