import numpy as np
import pandas as pd

from scripts.stable_base2007 import body_weight as W


def _runs(rows):
    t = pd.DataFrame(rows, columns=["race_id", "horse_id", "day", "weight", "diff"])
    return t.assign(day=pd.to_datetime(t.day)).sort_values(["horse_id", "day"]).reset_index(drop=True)


def test_reading_weights_and_changes():
    assert np.isnan(W.clean([0, 999, 250])).all() and W.clean([470]).tolist() == [470]
    assert [W.signed(b) for b in (b"+ 4", b"-12", b"  0")] == [4, -12, 0]
    assert np.isnan([W.signed(b) for b in (b"   ", b"+  ", b"---")]).all()


def test_past_columns_ignore_the_last_week_and_today_columns_use_only_todays_weight():
    runs = _runs([("a", "h1", "2020-01-01", 460, np.nan), ("b", "h1", "2020-02-01", 480, 20), ("c", "h1", "2020-02-27", 600, 99),
                  ("x", "h1", "2020-03-01", 490, 10), ("x", "h2", "2020-03-01", 450, np.nan), ("z", "h1", "2020-05-01", 700, 9)])
    data = pd.DataFrame({"race_id": "x", "horse_id": ["h1", "h2"], "race_date": pd.Timestamp("2020-03-01"), "carried_weight": [55.0, 54.0]})
    f = W.features(data, runs)
    own = {k: round(float(v), 4) for k, v in f.iloc[0].items()}
    assert own == {"bw_last": 480, "bw_last_diff": 20, "bw_last_dev5": 10, "bw_last_growth": 20, "bw_last_load": round(55 / 480, 4), "bw_last_field": 0,
                   "bw_today": 490, "bw_today_diff": 10, "bw_today_dev5": 20, "bw_today_gap": 10, "bw_today_load": round(55 / 490, 4), "bw_today_field": 20}
    assert f.iloc[1][W.PAST].isna().all() and f.iloc[1].bw_today_field == -20
    changed = runs.assign(weight=np.where(runs.race_id.isin(["x", "c", "z"]), 333.0, runs.weight))
    pd.testing.assert_frame_equal(f[W.PAST], W.features(data, changed, "past"))
