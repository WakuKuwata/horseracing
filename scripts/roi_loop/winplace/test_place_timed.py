import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import place_timed as P  # noqa: E402

DAYS = 400


def book(n_per_day, roi, hit, races_per_day):
    n = np.full(DAYS, float(n_per_day))
    rng = np.random.default_rng(int(roi * 1000) + int(hit * 100))
    paid = n * 100 * roi * (1 + 0.01 * rng.standard_normal(DAYS))
    return {"n": n, "cost": n * 100, "paid": paid, "hits": n * hit, "races": np.full(DAYS, float(races_per_day))}


def test_sixty_candidates():
    assert len(P.CANDS) == 60 and len(set(P.CANDS)) == 60


def test_select_prefers_more_races_then_hit_rate_then_lower():
    sel = np.ones(DAYS, bool)
    s = [book(2, 0.95, 0.20, 1.00), book(2, 1.20, 0.10, 1.02), book(2, 1.00, 0.35, 0.98), book(2, 0.50, 0.60, 3.0)]
    # 3 は下限で落ちる。0・1・2 は最大 1.02 の 95% 以上 → 的中率が最大の 2
    assert P.select(s, sel, 1.645) == 2
    # レース数が 95% 未満の案は、的中率が高くても選ばない
    s2 = [book(2, 0.95, 0.20, 1.00), book(2, 1.00, 0.50, 0.90)]
    assert P.select(s2, sel, 1.645) == 0


def test_select_needs_points_and_hits():
    sel = np.ones(DAYS, bool)
    few = book(0.5, 1.5, 0.3, 1.0)  # 200 点 < 300
    rare = book(2, 1.5, 0.03, 1.0)  # 的中 24 < 30
    assert P.select([few, rare], sel) is None
    assert P.select([book(2, 1.0, 0.3, 1.0)], np.zeros(DAYS, bool)) is None


def test_lower_matches_the_cluster_formula():
    rng = np.random.default_rng(3)
    cost = rng.integers(1, 6, 500) * 100.0
    paid = cost * rng.gamma(2, 0.47, 500)
    roi, lb, se = P.lower(cost, paid)
    e = paid - roi * cost
    assert math.isclose(se, math.sqrt(500 / 499 * (e ** 2).sum()) / cost.sum())
    assert math.isclose(lb, roi - 1.6448536269514722 * se)


def test_power_and_critical_value():
    assert math.isclose(P.phi_inv(0.975), 1.959964, abs_tol=1e-5)
    assert math.isclose(P.phi_inv(1 - P.ALPHA / 2), 3.3913, abs_tol=2e-3)
    # 回収率が線ちょうどなら見込みはほぼ 0・十分高ければほぼ 1・点数が増えると上がる
    assert P.power(0.90, 0.02, 1000, 1000) < 0.001
    assert P.power(1.10, 0.02, 1000, 1000) > 0.99
    assert P.power(0.97, 0.02, 1000, 4000) > P.power(0.97, 0.02, 1000, 1000)
    assert P.power(0.97, 0.02, 1000, 1000, points=1) > P.power(0.97, 0.02, 1000, 1000, points=2)


def test_gate_counts_years_without_purchase_as_below_the_line():
    by = {2013: 0.95, 2014: 0.92, 2015: None, 2016: 0.91, 2017: 0.99, 2018: 0.93}
    g = P.gate({"lower": 0.91}, by, 0.92, 0.6)
    assert g["years_at_or_above"] == 5 and g["pass"]
    by[2014] = 0.85
    g = P.gate({"lower": 0.91}, by, 0.92, 0.6)
    assert not g["2_years"] and not g["pass"]
    assert not P.gate({"lower": 0.91}, {y: 1.0 for y in range(2013, 2019)}, 0.92, 0.49)["pass"]


def test_inner_gate_uses_the_scoring_critical_value():
    sel = np.ones(DAYS, bool)
    assert math.isclose(P.INNER_Z, P.phi_inv(1 - P.ALPHA / 2))
    rng = np.random.default_rng(9)
    n = np.full(DAYS, 2.0)
    paid = n * 100 * 0.93 * rng.gamma(16, 1 / 16, DAYS)  # 回収率 約 93%・下限は 95% では 90% 超、3.39 では 90% 未満
    t = {"n": n, "cost": n * 100, "paid": paid, "hits": n * 0.3, "races": np.ones(DAYS)}
    _, lb95, se = P.lower(t["cost"], t["paid"])
    assert lb95 >= 0.90 > lb95 - (P.INNER_Z - 1.6448536269514722) * se
    assert P.select([t], sel, 1.6448536269514722) == 0 and P.select([t], sel) is None
