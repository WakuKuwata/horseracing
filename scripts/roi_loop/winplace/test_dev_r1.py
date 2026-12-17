import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_r1 as R  # noqa: E402


def _d(years=range(2001, 2006), races=150, seed=1) -> pd.DataFrame:
    rng, r = np.random.default_rng(seed), []
    for y in years:
        for i in range(races):
            n = 6 + i % 5
            q = rng.dirichlet(np.ones(n) * 2) + 0.01
            q, qp = q / q.sum(), rng.dirichlet(np.ones(n) * 2) + 0.01
            w = rng.choice(n, p=q)
            show = set(rng.choice(n, 3, replace=False, p=q)) | {w}
            for j in range(n):
                r.append({"race_id": f"{y}{i:08d}", "horse_number": j + 1, "year": y, "qw": q[j], "qp": qp[j], "Ow": .8 / q[j],
                          "Op": 1 + .2 / qp[j], "n": n, "lead": 900.0,
                          "f": rng.normal() + (j == w), "U_win": 1.1 * (j == w), "U_place": 1.2 * (j in show), "rk_win": j + 1.0, "rk_place": j + 1.0})
    return pd.DataFrame(r)


def test_predictions_of_a_year_do_not_use_that_year_or_later():
    d = _d()
    x = d.copy()
    late = x.year >= 2004
    for c in ("U_win", "U_place"):
        x.loc[late, c] = x.loc[late].groupby("race_id")[c].transform(lambda v: v.to_numpy()[::-1])
    a, b = (R.base_all(z, 2005) for z in (d, x))
    cols = [c for c in a if c.startswith(("M00_", "M1_"))]
    assert a.year.min() == 2003 and len(cols) == 8
    assert np.array_equal(a.loc[a.year <= 2004, cols], b.loc[b.year <= 2004, cols])
    assert not np.array_equal(a.loc[a.year == 2005, cols], b.loc[b.year == 2005, cols])


def test_win_probability_counts_both_horses_of_a_dead_heat():
    d = _d(years=range(2001, 2003))
    first = d.race_id.drop_duplicates()[:30]
    for rid in first:
        i = d.index[(d.race_id == rid) & (d.U_win == 0)][0]
        d.loc[i, "U_win"] = 0.6
    p = R.hit_probability(d[d.year == 2001], d[d.year == 2002], "M1")["win"]
    assert np.allclose(pd.Series(p).groupby(d[d.year == 2002].race_id.to_numpy()).sum(), 180 / 150)


def _r(**kw):
    n = {"roi": 1.1, "roi_top10_zero": 1.0}
    return {"chosen": {"2013": ["A", "win", 1.2, 20, None, "top1", "flat"], "2014": None}, "nested_2013_2018": n | kw, "current_2013_2018": {"roi": 0.95, "roi_top10_zero": 0.9}, "diff_vs_current": {"diff": 0.15},
            "final_choice_2010_2018": {"policy": ["B", "both", 1.2, 20, None, "top1", "flat"]}}


@pytest.mark.parametrize("r,u,ok", [(_r(), -0.1, True), (_r(), 0.1, False), (_r(roi_top10_zero=0.93), -0.1, False), (_r(roi=0.99996), -0.1, False)])
def test_gate_is_strict(r, u, ok):
    m = {f"{k}:B-M1": {"U": [-1, -2, -0.1], "R": [-1, -2, 1]} for k in ("win", "place")}
    m["place:B-M1"]["U"] = [-1, -2, u]
    m["win:A-M1"] = {"U": [-1, -2, -0.1], "R": [0.0, -2, 1]}
    assert R.gate(r, m)["pass"] is ok
    m["win:A-M1"]["R"] = [4e-6, -2, 1]  # 入れ子の年だけで使った型も見る・丸めない
    assert R.gate(r, m)["pass"] is False


def test_gate_stops_when_nothing_was_chosen():
    assert R.gate(_r() | {"final_choice_2010_2018": None}, {})["pass"] is False


def test_settlement_is_compared_by_day_and_ticket():
    n, days = 6, pd.to_datetime(["2013-01-05", "2013-01-06"])
    panel = pd.DataFrame([{"race_id": f"20130101010{i}", "horse_number": j + 1, "started": not (i == 1 and j == 0), "res_win": 300.0 * (j == 1), "res_place": 150.0 * (j in (1, 2)),
                           "hjc_win_n": 1, "hjc_place_n": 2} for i in range(2) for j in range(n)])
    panel["race_date"] = np.repeat(days, n)
    o = panel.assign(year=2013, st_win="valid", st_place="valid")
    o.loc[n, ["st_win", "st_place"]] = "refund"
    b = R.D.Book(o)
    m = {"win": np.ones(len(o), bool), "place": (o.horse_number == 2).to_numpy()}
    book = b.tickets(m, {k: np.full(len(o), 100.0) for k in m})
    R.check_settlement(o, b, panel, [(2013, m)], book)
    for c in ("cost", "paid", "refund"):
        with pytest.raises(SystemExit, match=f"SETTLE_MISMATCH:{c}"):
            R.check_settlement(o, b, panel, [(2013, m)], book | {c: book[c] + 1})
    with pytest.raises(SystemExit, match="tickets"):
        R.check_settlement(o, b, panel, [(2013, m)], book | {"tickets": book["tickets"].assign(paid=lambda z: z.paid + 1)})
