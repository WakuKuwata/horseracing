import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402
import r8dev as X  # noqa: E402


def world(races: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2003〜2018 年の小さな世界。取消(返還)と複勝の発売なしを含む。"""
    g, rows = np.random.default_rng(seed), []
    for y in range(2003, 2019):
        for r in range(races // 16):
            q = g.dirichlet(np.ones(8) * 2)
            o = g.choice(8, 8, False, q)
            out = g.integers(0, 8) if r % 9 == 0 else -1
            for i in range(8):
                rows.append({"race_id": f"{y}{r:04d}", "horse_number": i + 1, "race_date": pd.Timestamp(y, 1, 5) + pd.Timedelta(days=7 * (r % 20)), "year": y,
                             "started": i != out, "lead": 15 + r % 12, "hjc_win_n": 1, "hjc_place_n": 0 if r % 11 == 0 else 3,
                             "Ow": round(max(1.1, 0.95 / q[i]), 1), "Op": round(max(1.0, 0.4 / q[i]), 1), "w": float(i == o[0] and i != out), "p": float(i in o[:3] and i != out), "q": q[i]})
    d = pd.DataFrame(rows)
    d["res_win"], d["res_place"] = d.w * d.Ow * 100, d.p * d.Op * 100
    d["M1_p_win"], d["M1_p_place"] = d.q.clip(1e-4, 0.95), (d.q * 2.4).clip(1e-4, 0.95)
    d["M1_r_win"], d["M1_r_place"] = 1.05, 1.02
    for k, o in X.PRICE.items():
        d[f"st_{k}"] = X.W.status(d, pd.Series(k, index=d.index))
        d[f"U_{k}"] = np.where(d[f"st_{k}"] == "valid", d[f"res_{k}"] / 100 / d[o], np.nan)
    return d, d[X.KEYS + ["race_date", "started", "res_win", "res_place", "hjc_win_n", "hjc_place_n"]]


def test_yen_floors_to_100_and_drops_over_100_times():
    assert X.yen([1.0, 1.1, 2.5, 3.0, 5.0, 33.4, 99.9, 100.0, 100.1, 350.0]).tolist() == [10000, 9000, 4000, 3300, 2000, 200, 100, 100, 0, 0]


def test_recalibration_uses_only_earlier_years_and_never_buys_outside_the_zone():
    o, _ = world()
    z, _ = X.recalibrate(o)
    late = o.copy()
    m = late.year >= 2014
    late.loc[m, ["U_win", "U_place"]] = np.where(late.loc[m, ["U_win", "U_place"]].isna(), np.nan, 3.0)
    late.loc[m & (late.horse_number > 4), "U_win"] = 0.0
    z2, _ = X.recalibrate(late)
    for k in ("win", "place"):
        a, b = z[f"X_{k}"], z2[f"X_{k}"]
        pd.testing.assert_series_equal(a[z.year <= 2014], b[z.year <= 2014], check_exact=True)
        assert (a[z.year > 2014].dropna() != b[z.year > 2014].dropna()).all()
        raw = z[f"M1_p_{k}"] * z[f"M1_r_{k}"] * z[X.PRICE[k]]
        assert (a.notna() == (raw >= X.ZONE)).all()


def test_recalibration_returns_expected_total_equal_to_actual_on_its_training_years():
    o, _ = world(1600)
    z = o[o.year < 2018]
    _, coef = X.recalibrate(o)
    for k in ("win", "place"):
        a, b, c, n = coef[f"{k}:2018"]
        t = z[(z[f"M1_p_{k}"] * z[f"M1_r_{k}"] * z[X.PRICE[k]] >= X.ZONE) & (z[f"st_{k}"] == "valid")]
        p = 1 / (1 + np.exp(-(a + b * X.logit(t[f"M1_p_{k}"]))))
        hit = t[f"U_{k}"] > 0
        s = X.yen(t[X.PRICE[k]])
        assert n == len(t) and p.sum() == pytest.approx(hit.sum())
        assert (s * t[f"res_{k}"] / 100).sum() == pytest.approx((c * s * t[X.PRICE[k]] * t[f"M1_r_{k}"])[hit].sum())


def test_settlement_matches_by_ticket_and_catches_a_swap_inside_a_race():
    o, panel = world()
    i = o.index[(o.race_id == "20120001")][:2]  # 同着: 2 頭とも単勝が当たり
    o.loc[i, ["started", "hjc_place_n"]] = [True, 3]
    o.loc[o.race_id == "20120001", "res_win"] = 0.0
    o.loc[i, "res_win"], o.loc[i, "Ow"], o.loc[i, "M1_p_win"] = [210.0, 250.0], [4.0, 7.0], [0.4, 0.3]
    panel = o[panel.columns].copy()
    for k in X.PRICE:
        o[f"st_{k}"] = X.W.status(o, pd.Series(k, index=o.index))
        o[f"U_{k}"] = np.where(o[f"st_{k}"] == "valid", o[f"res_{k}"] / 100 / o[X.PRICE[k]], np.nan)
    z, _ = X.recalibrate(o)
    b, st = D.Book(z), X.plans(z)["plan"]
    j = z.index[z.race_id == "20120001"][:2]
    st["win"][j] = [2500, 1400]
    t = X.book(b, st)
    assert t["n"].sum() > 100 and t["refund"].sum() > 0 and (z.st_place[st["place"] > 0] == "no_sale").any()
    X.check_settlement(z, b, panel, st, t)
    swapped = panel.copy()
    swapped.loc[i, "res_win"] = [250.0 * 1400 / 2500, 210.0 * 2500 / 1400]  # 日とレースの合計・払戻の一覧は同じで、馬だけが違う
    with pytest.raises(SystemExit, match="SETTLE_MISMATCH:ticket"):
        X.check_settlement(z, b, swapped, st, t)


def test_unsorted_rows_are_refused():
    o, panel = world()
    assert X.evaluate(o, panel)["stats"]["plan"]["tickets"] > 100
    with pytest.raises(SystemExit, match="ROWS_NOT_SORTED"):
        X.evaluate(o.sample(frac=1, random_state=1).reset_index(drop=True))


def test_places_probabilities_sum_and_match_simulation():
    w = np.array([[0.4, 0.3, 0.2, 0.1, 0.0], [0.5, 0.2, 0.1, 0.1, 0.1]])
    p = X.places(w, np.array([False, True]))
    assert p.sum(1) == pytest.approx([2, 3])
    g = np.random.default_rng(0)
    with np.errstate(divide="ignore"):
        r = np.argsort(-(np.log(w)[None] + g.gumbel(size=(200_000, 2, 5))), axis=2)
    for i, k in ((0, 2), (1, 3)):
        assert np.bincount(r[:, i, :k].ravel(), minlength=5) / 200_000 == pytest.approx(p[i], abs=0.005)


def good() -> dict:
    return {"roi": 1.1, "lower95": 1.05, "lower95_week": 1.04, "by_year": {y: 1.1 if y < 2016 else 0.9 for y in X.YEARS}, "roi_top10_races_zero": 1.08}


@pytest.mark.parametrize("change,ratio,required,key", [({}, 1.0, 1.1, None), ({"lower95": 1.0}, 1.0, 1.05, "1_lower_gt_100"), ({"lower95_week": 0.99}, 1.0, 1.05, "1_lower_gt_100"),
                                                         ({"by_year": {y: 1.1 if y < 2015 else 0.9 for y in X.YEARS}}, 1.0, 1.05, "2_six_of_nine_years"), ({"roi_top10_races_zero": 1.0}, 1.0, 1.05, "4_top10_races_zero"),
                                                         ({}, 0.94, 1.05, "5_actual_over_expected"), ({}, 1.11, 1.05, "5_actual_over_expected"), ({}, 1.0, 1.11, "6_reaches_required")])
def test_gate(change, ratio, required, key):
    g = X.gate(good() | change, {"roi": 1.0}, ratio, required)
    assert g["pass"] == (key is None) and [k for k, v in g.items() if k != "pass" and not v] == ([key] if key else [])


def test_gate_fails_when_nothing_is_bought_and_current_is_only_reported():
    assert not X.gate(None, {"roi": 1.0}, None, np.inf)["pass"]
    g = X.gate(good(), {"roi": 1.1}, 1.0, 1.05)
    assert g["pass"] and not g["3_above_current"]
    assert X.gate(good(), None, 1.0, 1.05)["pass"]
