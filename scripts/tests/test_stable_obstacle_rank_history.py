from datetime import date

import pytest

from scripts.jrdb_archive200 import stable_obstacle_rank_history as replay


def test_rank_only_selects_verified_starters_and_rejects_disagreement(monkeypatch):
    native = replay.legacy
    day = date(2026, 11, 7)
    raw_starts = [
        (
            day.isoformat(),
            "race",
            "horse-a",
            1,
            3,
            "09",
            3100,
            3,
            None,
            None,
            "finished",
            1,
        ),
        (
            day.isoformat(),
            "race",
            "horse-b",
            2,
            3,
            "09",
            3100,
            3,
            None,
            None,
            "stopped",
            None,
        ),
        (
            day.isoformat(),
            "race",
            "horse-c",
            3,
            3,
            "09",
            3100,
            3,
            None,
            None,
            "finished",
            2,
        ),
    ]
    monkeypatch.setattr(native, "sed_history", lambda _: raw_starts)
    observed = replay._metadata(
        None,
        {
            ("race", "horse-a", 1): ("finished", 1),
            ("race", "horse-b", 2): ("stopped", None),
        },
    )
    assert list(observed.columns) == native.HISTORY
    assert observed.horse_number.tolist() == [1, 2]
    assert observed.loc[observed.horse_number.eq(2), "finish_order"].isna().all()
    with pytest.raises(ValueError, match="HISTORY_OUTCOME_CHANGED"):
        replay._metadata(None, {("race", "horse-a", 1): ("finished", 2)})
    with pytest.raises(ValueError, match="HISTORY_ROSTER_CHANGED"):
        replay._metadata(None, {("race", "horse-d", 3): ("finished", 2)})
