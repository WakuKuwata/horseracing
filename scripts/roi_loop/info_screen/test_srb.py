"""SRB の読み取り(隊列・ラップ)と、7 日以上前の走だけを使うこと。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import srb as B


def test_corner_string_gives_gap_to_leader_and_lane():
    c = B.corner("(*3,6)(2,9)-15,14=1")
    assert c == {3: (0, 0), 6: (0, 1), 2: (1, 0), 9: (1, 1), 15: (3, 0), 14: (4, 0), 1: (9, 0)}
    assert B.corner("1,2,1") == {} and B.corner("") == {}


def test_shape_is_last_600_minus_earlier_pace_per_600():
    laps = "".join(f"{v:03d}" for v in (120, 110, 110, 120, 120, 130)).ljust(54)
    assert B.shape(laps, 1200) == pytest.approx(37.0 - 34.0)
    odd = "".join(f"{v:03d}" for v in (60, 110, 110, 120, 120, 120)).ljust(54)  # 1100m は最初が 100m
    assert B.shape(odd, 1100) == pytest.approx(36.0 - 28.0 / 500 * 600)
    assert np.isnan(B.shape(laps, 1400)) and np.isnan(B.shape(laps, 1000))


def test_only_runs_at_least_seven_days_old_are_used():
    r = pd.DataFrame({"race_id": list("abcd"), "horse_id": "h", "race_date": pd.to_datetime(["2020-01-01", "2020-01-08", "2020-01-15", "2020-01-16"])})
    for c in B.RUN:
        r[c] = [1.0, 2.0, 6.0, 100.0]
    t = pd.DataFrame({"race_id": ["x", "y"], "horse_id": ["h", "z"], "race_date": pd.to_datetime(["2020-01-22", "2020-01-22"])})
    x = B.project(t, r)
    assert x.r_prev_gap4[0] == 6.0 and x.r_mean3_gap4[0] == 3.0 and x[B.COLS].iloc[1].isna().all()


def test_against_values_have_the_right_sign():
    n = 8
    rows = [{"race_id": f"r{d:02d}", "horse_id": f"h{i}", "race_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=d), "venue": "05", "track": 1, "distance": 1600,
             "finish": i + 1 if d == 24 else (i * 3) % n + 1, "rank4": i + 1, "gap4": i, "lane": 0, "move": 0, "raw_shape": 3.0 if d == 24 else 0.0,
             "ag_lane4": 0, "ag_straight": 0} for d in range(25) for i in range(n)]
    x = B.derive(pd.DataFrame(rows))
    last = x[x.race_id == "r24"].reset_index(drop=True)  # 上がりがかかった流れ・前の馬がそのまま残ったレース
    assert last["shape"][0] == pytest.approx(3.0) and last.ag_pace[0] > 0 > last.ag_pace[n - 1]
    assert last.ag_race[0] < 0 < last.ag_race[n - 1] and x[x.race_id == "r05"].ag_race.isna().all()
