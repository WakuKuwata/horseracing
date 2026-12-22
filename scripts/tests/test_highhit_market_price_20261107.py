from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1]/"roi_explore/highhit_market_price_20261107/run.py"
SPEC = importlib.util.spec_from_file_location("highhit_market_price", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def inputs():
    rows, raw = [], []
    dates = ["2022-01-05", "2022-01-06", "2025-01-05", "2025-01-06"]
    for i, date in enumerate(dates):
        odds = np.array([2., 4., 8., 12., 16., 24.]) * (2 if i == 1 else 1)
        q = (1/odds)/(1/odds).sum()
        mev = np.array([.8, .08, .05, .03, .02, .02])
        pred = np.array([.4, .3, .15, .05, .05, .05])
        plus = np.sqrt(q*mev)
        plus /= plus.sum()
        for j in range(6):
            row = {"race_id": f"2022{i:08d}", "horse_id": str(j+1), "horse_number": j+1,
                   "race_date": date, "year": int(date[:4]), "field_size": 6, "won": int(j == i%2), "odds": odds[j]}
            rows.append({**row, "q": q[j], "p_mev": mev[j], "p_pred_preweight": pred[j],
                         "roi_only": q[j], "plus_prediction": plus[j]})
            raw.append({**row, "race_ok": True, "dead_heat": False})
    meta = {"coefficients": {}, "population": {"evaluation_rows": len(rows), "evaluation_races": 4,
                                               "evaluation_days": 4, "evaluation_from": min(dates),
                                               "evaluation_through": max(dates)}}
    for year in (2022, 2025):
        part = [date for date in dates if date.startswith(str(year))]
        meta["coefficients"][str(year)] = {}
        for model, coefficients in (("roi_only", {"q": 1., "p_mev": 0.}),
                                    ("plus_prediction", {"q": .5, "p_mev": .5, "p_pred_preweight": 0.})):
            meta["coefficients"][str(year)][model] = {
                "converged": True, "fit_from": "2020-01-01", "fit_through": f"{year-1}-12-31",
                "score_from": min(part), "score_through": max(part), "coefficients": coefficients}
    return pd.DataFrame(rows), meta, pd.DataFrame(raw)


def test_softmax_reconstruction_and_price_consistency():
    source, metadata, raw = inputs()
    frame, audit = m.prepare(source, metadata, raw)
    assert len(frame) == 24
    assert frame.groupby("race_id").price_consistent.first().tolist() == [True, False, True, True]
    assert max(v["maximum_absolute_error"] for year in audit.values() for v in year.values()) < 1e-12
    assert frame.groupby("race_id").p_plus_prediction.sum().to_numpy() == pytest.approx(np.ones(4))


@pytest.mark.parametrize("fault", ["future", "not_converged", "wrong_component", "wrong_probability", "q", "missing", "number", "date", "label", "odds"])
def test_lineage_and_field_changes_rejected(fault):
    source, metadata, raw = inputs()
    if fault == "future":
        metadata["coefficients"]["2022"]["roi_only"]["fit_through"] = "2022-01-01"
    elif fault == "not_converged":
        metadata["coefficients"]["2022"]["roi_only"]["converged"] = False
    elif fault == "wrong_component":
        metadata["coefficients"]["2022"]["roi_only"]["coefficients"]["p_pred_full"] = .1
    elif fault == "wrong_probability":
        source.loc[0, "plus_prediction"] += .01
        source.loc[1, "plus_prediction"] -= .01
    elif fault == "q":
        source.loc[0, "q"] += .01
        source.loc[1, "q"] -= .01
    elif fault == "missing":
        raw = raw.iloc[1:]
    elif fault == "number":
        raw.loc[0, "horse_number"] = 8
    elif fault == "date":
        raw.loc[0, "race_date"] = "2022-01-06"
    elif fault == "label":
        raw.loc[0, "won"] = 0
    else:
        raw.loc[0, "odds"] += .1
    with pytest.raises(ValueError):
        m.prepare(source, metadata, raw)


def test_all_eighteen_inclusive_conditions_and_outcome_independence():
    source, metadata, raw = inputs()
    frame, _ = m.prepare(source, metadata, raw)
    for model in m.MODELS:
        frame[f"p_{model}"] = .4
        frame[f"ev_{model}"] = 1.2
    before = m.select_bets(frame, "priceconsistent")
    assert len(list(m.selectors())) == 18
    assert before.policy.nunique() == 18
    assert len(before.loc[before.policy.eq("roi_only__win_ge_040__ev_ge_120")]) == len(frame)
    frame.y_win = 0
    frame.win_return_yen = 9999
    after = m.select_bets(frame, "priceconsistent")
    assert before[["policy", "race_id", "horse_id"]].equals(after[["policy", "race_id", "horse_id"]])


def test_main_vs_sensitivity_and_period_accounting():
    source, metadata, raw = inputs()
    frame, _ = m.prepare(source, metadata, raw)
    summary, bets, daily, periods, annual, decision = m.evaluate(frame, b=50)
    assert summary["cohorts"]["priceconsistent"]["races"] == 3
    assert summary["cohorts"]["alloriginal"]["races"] == 4
    assert len(periods) == 108 and len(annual) == 72
    assert len(daily) == 126
    assert len(decision["cells"]) == 18
    assert not decision["any_historical_candidate"]
    assert all(p["intervals"] is None and not p["can_support"]
               for p in summary["cohorts"]["alloriginal"]["policies"])
    assert not bets.loc[bets.cohort.eq("priceconsistent"), "race_id"].eq("202200000001").any()
    row = next(p for p in summary["cohorts"]["priceconsistent"]["policies"]
               if p["policy"] == "plus_prediction__win_ge_040__ev_ge_100")
    assert row["n"] == 3 and row["hits"] == 2 and row["roi"] == pytest.approx(4/3)


def test_win_only_quality_and_empty_policy_preservation():
    source, metadata, raw = inputs()
    frame, _ = m.prepare(source, metadata, raw)
    for model in m.MODELS:
        frame[f"ev_{model}"] = .1
    summary, bets, _, _, _, decision = m.evaluate(frame, b=20)
    assert bets.empty
    assert len(summary["cohorts"]["priceconsistent"]["policies"]) == 18
    for p in summary["cohorts"]["priceconsistent"]["policies"]:
        assert p["roi"] is None and p["intervals"]["roi"]["undefined_replicates"] == 20
    assert not decision["any_historical_candidate"]
    q = m.quality(frame, "roi_only")
    expected = np.mean((frame.p_roi_only-frame.y_win)**2)
    assert q["brier"] == pytest.approx(expected)
    assert "top3" not in q


def test_gate_cannot_be_passed_by_sensitivity_or_low_frequency():
    point = {"roi": 1.2, "n": 400, "days": 60, "race_coverage": .2, "hit_rate": .3,
             "intervals": {"roi": {"ci": [1.01, 1.4]}}}
    assert m.gate(point, point)["historical_candidate"]
    recent = copy.deepcopy(point)
    recent["race_coverage"] = .09
    assert not m.gate(point, recent)["historical_candidate"]
