import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402


def _o(days: int = 2) -> pd.DataFrame:
    r = []
    for i in range(days):
        for n in range(1, 4):
            r.append({"race_id": f"2013010101{i + 1:02d}", "horse_number": n, "race_date": pd.Timestamp("2013-01-05") + pd.Timedelta(days=i),
                      "Ow": [2.0, 5.0, 30.0][n - 1], "Op": [1.2, 2.0, 8.0][n - 1], "st_win": "valid", "st_place": "valid",
                      "res_win": [0.0, 500.0, 0.0][n - 1], "res_place": [120.0, 180.0, 0.0][n - 1],
                      "M1_win": [0.3, 0.25, 0.05][n - 1], "M1_place": [0.9, 0.5, 0.1][n - 1]})
    return pd.DataFrame(r)


def test_pick_one_per_race_is_the_highest_and_respects_the_price_cap():
    ev, price, rid = np.array([1.2, 1.3, 1.3, 0.9, 1.05]), np.array([3, 30, 4, 2, 9.0]), np.array([0, 0, 0, 1, 1])
    assert D.pick(ev, price, rid, 1.0, None, "top1").tolist() == [False, True, False, False, True]
    assert D.pick(ev, price, rid, 1.0, 20, "top1").tolist() == [False, False, True, False, True]
    assert D.pick(ev, price, rid, 1.3, None, "all").tolist() == [False, True, True, False, False]
    assert not D.pick(ev, price, rid, 1.3, None, "all", strict=True).any()
    assert not D.pick(ev, price, rid, 9.0, None, "top1").any()


def test_stake_bands():
    assert D.stake(np.array([1.0, 1.05, 1.1, 1.2, 1.4]), "banded").tolist() == [100, 200, 300, 400, 500]


def test_book_counts_money_once_and_keeps_refunds_out_of_the_denominator():
    o = _o()
    o.loc[1, "st_win"] = "refund"
    b = D.Book(o)
    t = b.policy("M1", ("both", 1.0, None, None, "all"), "flat")
    # 単勝は 5 番人気価格の 2 番と 30 倍の 3 番、複勝は 1 番と 2 番(期待払戻 1.08・1.0)
    assert t["n"].tolist() == [3, 4] and t["cost"].tolist() == [300, 400] and t["refund"].tolist() == [100, 0]
    assert t["paid"].tolist() == [300, 800] and t["hits"].tolist() == [2, 3] and t["races"].tolist() == [1, 1]
    s = D.summary(t, b, np.array([True, True]))
    assert s["roi"] == round(1100 / 700, 4) and s["roi_with_refund"] == round(1200 / 800, 4) and s["race_share"] == 1.0


def test_deviance_diff_prefers_the_true_mean():
    rng = np.random.default_rng(1)
    u = rng.binomial(1, 0.2, 200000) * 1.5
    assert D.deviance_diff(u, np.full(len(u), 0.3), np.full(len(u), 0.4)).mean() < 0


def test_the_policy_list_is_the_registered_one():
    assert len(D.POLICIES) == 88 and len(D.POLICIES) * len(D.STAKES) * len(D.MODELS) == 528
