"""第 6 回の手順の部品の検査(合成データ・実データの勝敗は読まない)。

  training/.venv/bin/python -m pytest scripts/roi_loop/timed/test_r6.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import r6 as R  # noqa: E402


def _races(rng, n_races=4000, field=10, a=1.0, b=0.0, years=(2010, 2011, 2012)):
    rid = np.repeat([f"{i:08d}" for i in range(n_races)], field)
    log_q0 = np.log(rng.dirichlet(np.ones(field) * 1.5, n_races).ravel())
    f = rng.normal(0, 0.5, n_races * field)
    u = a * log_q0 + b * f
    p = R._softmax(u, pd.Series(rid))
    cum = pd.Series(p).groupby(rid).cumsum().to_numpy()
    draw = np.repeat(rng.random(n_races), field)
    prev = np.r_[0, cum[:-1]]
    prev[np.r_[True, rid[1:] != rid[:-1]]] = 0
    win = (draw >= prev) & (draw < cum)
    odds_t = np.exp(-log_q0) * 0.8
    day = pd.to_datetime("2010-01-01") + pd.to_timedelta(np.repeat(np.arange(n_races) // 24, field), unit="D")
    yr = np.repeat(np.array(years)[np.arange(n_races) * len(years) // n_races], field)
    d = pd.DataFrame({"race_id": rid, "race_date": day, "year": yr, "horse_number": np.tile(np.arange(1, field + 1), n_races),
                      "O": odds_t, "lead": 20.0, "log_q": log_q0, "f": f, "odds": odds_t * np.exp(rng.normal(0, 0.1, len(odds_t))),
                      "win": win, "pay": np.where(win, odds_t * 100, 0.0), "y": win.astype(float)})
    d["rank"] = d.groupby("race_id").O.rank(method="min")
    d["field_n"] = field
    return d


def test_clogit_recovers_parameters():
    rng = np.random.default_rng(0)
    d = _races(rng, n_races=6000, a=1.2, b=0.8)
    starts = np.flatnonzero(np.r_[True, d.race_id.to_numpy()[1:] != d.race_id.to_numpy()[:-1]])
    th = R._clogit(np.c_[d.log_q, d.f], d.y.to_numpy(), starts)
    assert abs(th[0] - 1.2) < 0.08 and abs(th[1] - 0.8) < 0.08


def test_oos_year_uses_only_earlier_years():
    rng = np.random.default_rng(1)
    d = _races(rng, n_races=3000)
    a = R.oos_year(d, 2012)
    e = d.copy()
    cur = e.year == 2012
    e.loc[cur, ["win", "pay", "y", "odds"]] = e.loc[cur, ["win", "pay", "y", "odds"]].sample(frac=1, random_state=3).to_numpy()
    b = R.oos_year(e, 2012)
    assert np.array_equal(a[["p", "p0", "r", "r0"]].to_numpy(), b[["p", "p0", "r", "r0"]].to_numpy())
    assert R.oos_year(d, 2010) is None


def test_bet_mask_top1_one_per_race_and_threshold():
    o = pd.DataFrame({"race_id": ["a"] * 3 + ["b"] * 3, "horse_number": [1, 2, 3] * 2, "O": [2.0, 5, 10, 3, 3, 30],
                      "p": [0.6, 0.25, 0.15, 0.4, 0.4, 0.2], "p0": [0.5] * 6, "r": [1.0] * 6, "r0": [1.0] * 6})
    m_all = R.bet_mask(o, (1.1, None, False, "all"))
    assert m_all.tolist() == [True, True, True, True, True, True]  # 1.2・1.25・1.5・1.2・1.2・6.0
    m_top = R.bet_mask(o, (1.1, None, False, "top1"))
    assert m_top.tolist() == [False, False, True, False, False, True]
    m_cap = R.bet_mask(o, (1.1, 10, False, "top1"))
    assert m_cap.tolist() == [False, False, True, True, False, False]  # 同値は馬番の小さい方


def test_select_prefers_more_races_then_hit_rate():
    days = np.arange(np.datetime64("2010-01-01"), np.datetime64("2012-01-01"))
    P = {"day_year": pd.DatetimeIndex(days).year.to_numpy(), "days": days}
    D = len(days)

    def st(n_per_day, roi, hit, races):
        n = np.full(D, float(n_per_day))
        return {"n": n, "p": n * 100 * roi, "h": n * hit, "races_y": np.r_[np.zeros(2010), races, races, np.zeros(18)]}
    s = [st(2, 0.95, 0.1, 500), st(2, 1.20, 0.05, 520), st(2, 1.0, 0.30, 505), st(2, 0.5, 0.5, 900)]
    # 候補 3(回収率 0.5)は下限で落ちる。0・1・2 は下限を満たす。最大 520 の 5% 以内は全部 → 的中率が最大の 2
    assert R.select(P, s, 2012) == 2
    assert R.select(P, s, 2010) is None  # 前の年が無い


def test_lower_cluster_and_gates_cover_truth():
    rng = np.random.default_rng(5)
    n = 3000
    stake = np.full(n, 1000.0)
    pay = rng.gamma(0.5, 2 * 950.0, n)  # 平均 950 = 回収率 0.95・重い裾
    lb = R._lower_cluster(stake, pay)
    roi = pay.sum() / stake.sum()
    assert lb < roi and roi - lb < 0.1


def test_gates_simultaneous_lower_below_estimate():
    rng = np.random.default_rng(7)
    d = _races(rng, n_races=6000)
    oo = {"prev": d.assign(p=0.1, p0=0.1, r=1.0, r0=1.0), "t10": d.assign(p=0.1, p0=0.1, r=1.0, r0=1.0),
          "tyb": d.assign(p=0.1, p0=0.1, r=1.0, r0=1.0)}
    res = {}
    for tp in R.TPS:
        m = (d.horse_number <= 2).to_numpy()
        res[tp] = {"proc": m, "C1": np.ones(len(d), bool), "C2": m.copy(), "C3": np.zeros(len(d), bool), "chosen": {}}
    g = R.gates(oo, res, boot=2000)
    for tp in R.TPS:
        assert g[tp]["lower"] < g[tp]["roi"]
        assert abs(g[tp]["controls"]["C2"]["diff"]) < 1e-12  # 同じ購入なら差 0
        assert g[tp]["controls"]["C2"]["lower"] <= 0 and not g[tp]["reference_buy"]  # 同じ購入では対照に勝たない
        assert np.isfinite(g[tp]["lower"])
        assert g[tp]["controls"]["C3"].get("no_bets")
