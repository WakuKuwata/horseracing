import datetime as dt

import pytest
from scripts.stable_obstacle2007 import on_v9 as V


def _pooled(win, top2=(-0.001, -0.002, 0.001), top3=(-0.001, -0.002, 0.001)):
    return {m: {"delta": d, "ci95": [lo, hi]} for m, (d, lo, hi) in zip(V.ta.METRICS, (win, top2, top3), strict=True)}


@pytest.mark.parametrize("pooled, recent, want", [
    (_pooled((-0.02, -0.03, -0.01)), -0.01, "REMAINS"),
    (_pooled((-0.02, -0.03, 0.001)), -0.01, "NOT_SHOWN"),
    (_pooled((-0.02, -0.03, -0.01)), 0.001, "NOT_SHOWN"),
    (_pooled((-0.02, -0.03, -0.01), top2=(0.001, -0.001, 0.002)), -0.01, "NOT_SHOWN"),
    (_pooled((-0.02, -0.03, -0.01), top3=(0.002, 0.001, 0.003)), -0.01, "HARM")])
def test_the_rule_needs_the_win_interval_the_place_points_and_the_recent_years(pooled, recent, want):
    assert V.decide(pooled, _pooled((recent, -1, 1))) == want


def test_the_extended_arm_uses_the_half_before():
    assert V._before(dt.date(2026, 7, 1)) == dt.date(2026, 1, 1)
    assert V._before(dt.date(2026, 1, 1)) == dt.date(2025, 7, 1)
