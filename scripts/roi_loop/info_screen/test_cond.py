"""cond.py(今回の出走条件・市場の見込みとの差)の単体テスト。

  training/.venv/bin/python -m pytest scripts/roi_loop/info_screen/test_cond.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cond as C


def _kyi(rows):
    base = {"frame": "1", "carried": "550", "appr": "", "aff": "栗東", "prev": "", "jockey": "J1", "trainer": "T1", "owner": "O", "earned": "100", "shutoku": "400", "blinker": "",
            "hoof": "", "class_code": "", "transport": "2", "demotion": "0", "gtype": "", "rest": "", "nth": "", "ndays": "", "horank": "", "kyrank": ""}
    return pd.DataFrame([{**base, **r, "day": pd.Timestamp(r["day"])} for r in rows])


def test_conditions_compare_with_the_previous_entry_only():
    k = _kyi([{"race_id": "1", "horse_id": "a", "horse_number": 1, "day": "2015-01-04"},
              {"race_id": "2", "horse_id": "a", "horse_number": 1, "day": "2015-02-01", "jockey": "J2", "carried": "570", "prev": "1234567820150104", "blinker": "1", "gtype": "B2", "horank": "C"},
              {"race_id": "2", "horse_id": "b", "horse_number": 2, "day": "2015-02-01", "carried": "530", "appr": "3"},
              {"race_id": "3", "horse_id": "a", "horse_number": 1, "day": "2015-03-01", "jockey": "J1", "aff": "大井"}])
    a = C.side_a(k).set_index(["race_id", "horse_id"])
    assert a.loc[("1", "a"), ["a_jockey_change", "a_carried_chg", "a_rest_days"]].isna().all()
    x = a.loc[("2", "a")]
    assert (x.a_jockey_change, x.a_jockey_return, x.a_carried_chg, x.a_carried_rel, x.a_rest_days, x.a_blinker_chg, x.a_gekiso_type, x.a_hoboku_rank) == (1, 0, 2, 2, 28, 1, 6, 2)
    assert a.loc[("2", "b"), "a_apprentice"] == 3 and a.loc[("2", "b"), "a_no_rel"] == 1
    assert tuple(a.loc[("3", "a"), ["a_jockey_change", "a_jockey_return", "a_local"]]) == (1, 1, 1)


def test_record_counts_only_runs_seven_days_before():
    r = pd.DataFrame({"_day": np.array(["2015-01-04", "2015-01-11", "2015-01-12"], "datetime64[D]"), "_n": 1.0, "_w": [1.0, 0.0, 1.0], "_q": [0.2, 0.3, 0.4]})
    t = pd.DataFrame({"_day": np.array(["2015-01-18"] * 3, "datetime64[D]")})
    n, e = C.exc(r, t, pd.Series(["J"] * 3), pd.Series(["J", "X", None]), 50.0)
    assert np.allclose(n[:2], [np.log1p(2), 0]) and np.isnan(n[2])
    assert np.isclose(e[0], (1 - 0.5) / 52) and np.isnan(e[1:]).all()


def test_record_of_the_last_year_drops_older_runs():
    r = pd.DataFrame({"_day": np.array(["2013-01-04", "2014-12-01"], "datetime64[D]"), "_n": 1.0, "_w": [1.0, 0.0], "_q": [0.2, 0.3]})
    t = pd.DataFrame({"_day": np.array(["2015-01-18"], "datetime64[D]")})
    assert np.isclose(C.exc(r, t, pd.Series(["J", "J"]), pd.Series(["J"]), 50.0, 365)[1][0], -0.3 / 51)
