"""r12 の当てはめと判定: 効く列は進み、乱数の列は進まない。係数はその半期より前だけで決まる。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r12 as R


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(3)
    days = [d for y in range(2011, 2019) for d in pd.date_range(f"{y}-01-05", f"{y}-12-28", periods=60)]
    n, races = 10, [(d, k) for d in days for k in range(12)]
    m = len(races)
    mkt, info, f = rng.normal(0, 1, (m, n)), rng.normal(0, 1, (m, n)), rng.normal(0, 0.2, (m, n))
    u = mkt + f + 0.25 * info
    win = (u + rng.gumbel(size=(m, n))).argmax(1)
    d = pd.DataFrame({"race_id": np.repeat([f"{d:%Y%m%d}{k:02d}" for d, k in races], n), "horse_id": np.tile(np.arange(n).astype(str), m),
                      "race_date": np.repeat([d for d, _ in races], n), "f": f.ravel(), "good": info.ravel(), "noise": rng.normal(0, 1, m * n),
                      "y_win": (np.arange(n) == win[:, None]).ravel().astype(int)})
    d["log_q"] = (mkt - np.log(np.exp(mkt).sum(1, keepdims=True))).ravel()
    d["half"] = R.half(d.race_date)
    return d


def test_only_information_beyond_the_final_market_advances(table):
    rep = R.evaluate(table, table[R.KEYS].assign(log_qt=table.log_q), {"good": "good", "noise": "noise"})
    assert rep["arms"]["good"]["advance"] and not rep["arms"]["noise"]["advance"]
    assert rep["halves"][0] == "2012-2" and rep["halves"][-1] == "2018-2"
    assert rep["arms"]["good"]["final"]["vs_control"]["years"] == 7
    assert rep["arms"]["good"]["coef"]["2018-2"]["arm"][2] == pytest.approx(0.25, abs=0.06)


def test_coefficients_ignore_the_scored_half_and_later(table):
    before = R.walk(table, "good", ["2015-1"])["2015-1"]["arm"]
    later = table.copy()
    m = later.half >= "2015-1"
    later.loc[m, "good"] = -later.loc[m, "good"]
    assert np.array_equal(before, R.walk(later, "good", ["2015-1"])["2015-1"]["arm"])


def test_races_without_the_new_column_keep_the_current_rule(table):
    h = table.copy()
    last = h.race_date.max()
    h.loc[(h.race_date == last) & (h.horse_id == "0"), "good"] = np.nan
    u = h[h.race_date == last].reset_index(drop=True)
    u = u.assign(horse_number=u.horse_id.astype(int), year=2018, log_qt=u.log_q, Ow=0.8 / np.exp(u.log_q)).drop(columns=["good", "noise"])
    new, now = R.book(u, h, "good")
    assert len(now) and new.equals(now)
