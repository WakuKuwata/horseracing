"""Check feature-only replay and independent-zero exposure handling."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/relative_ability_replay_20261103.py"
spec = importlib.util.spec_from_file_location("relative_replay_tested", SOURCE)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def field():
    d = pd.DataFrame({"race_id": ["r"] * 3, "horse_id": ["a", "b", "c"],
                      "horse_number": [1, 2, 3], "field_size": [3] * 3,
                      "won": [False, True, False], "odds": [2., 3., 4.]})
    for col in replay.features.AXES:
        d[col] = [0.1, 0.2, np.nan]
    return d


def test_relative_replay_preserves_inputs_and_ignores_results():
    d = field()
    out = replay.add_relative(d)
    pd.testing.assert_frame_equal(out[d.columns], d, check_exact=True)
    d["won"] = ~d.won
    d["odds"] *= 100
    altered = replay.add_relative(d)
    pd.testing.assert_frame_equal(out[replay.features.EXTRA], altered[replay.features.EXTRA], check_exact=True)
    assert out.career_win_rate_vs_field.iloc[0] == pytest.approx(-0.1)
    assert out.career_win_rate_field_rank.iloc[0] == 0.5


def test_relative_replay_rejects_incomplete_field():
    with pytest.raises(ValueError, match="complete"):
        replay.add_relative(field().iloc[:2])


def test_four_arm_accounting_uses_official_payouts():
    d = field()
    d["race_date"] = "2026-10-31"
    d["post_time"] = "2026-10-31T01:00:00Z"
    d["payout_yen"] = [0, 430, 0]
    for arm in replay.ARMS:
        d[arm + "_ev"] = [1.3, 1.4, 1.]
    result = replay.metrics.summary(d, "flat100")
    assert len(result["arms"]) == 4
    for stats in result["arms"].values():
        assert stats["n_hits"] == 1
        assert stats["profit_yen"] == 230
    assert result["query_minus_row"]["profit_difference_yen"] == 0
    assert result["query_minus_row"]["roi_ci95"] is None
