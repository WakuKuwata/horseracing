from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1]/"roi_explore/highhit_calibrated_market_20261107/run.py"
SPEC = importlib.util.spec_from_file_location("highhit_calibrated_market", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def inputs():
    rows, raw = [], []
    dates = ["2010-01-05", "2012-12-24", "2013-01-05", "2013-01-06", "2025-01-05", "2025-01-06"]
    for i, date in enumerate(dates):
        odds = np.array([2., 4., 8., 12., 16., 24.])*(2 if i == 3 else 1)
        q = (1/odds)/(1/odds).sum()
        ens = np.array([.9, .12, .09, .05, .03, .02])
        calibrated = np.sqrt(q*ens)
        calibrated /= calibrated.sum()
        for j in range(6):
            row = {"race_id": f"{date[:4]}{i:08d}", "horse_id": str(j+1), "horse_number": j+1,
                   "race_date": date, "year": int(date[:4]), "odds": odds[j], "q": q[j], "won": int(j == i%2),
                   "race_ok": True, "dead_heat": False}
            raw.append({**row, "field_size": 6})
            if int(date[:4]) >= 2013:
                rows.append({**row, "p_ens": ens[j], "p_calibrated_q_ens": calibrated[j]})
    source, original = pd.DataFrame(rows), pd.DataFrame(raw)
    recipes = {}
    for year, part in source.groupby("year"):
        train = original.loc[original.year.lt(year)]
        recipes[str(year)] = {"training_min": train.race_date.min(), "training_max": train.race_date.max(),
                              "training_races": train.race_id.nunique(), "training_horses": len(train),
                              "application_min": part.race_date.min(), "application_max": part.race_date.max(),
                              "application_races": part.race_id.nunique(),
                              "fits": {m.MODEL: {"success": True, "coefficients": [.5, .5]}}}
    return source, recipes, original


def test_calibrated_reconstruction_and_raw_ensemble_not_normalized():
    source, recipes, raw = inputs()
    prepared, records = m.prepare(source, recipes, raw)
    assert len(prepared) == 24
    assert prepared.groupby("race_id").price_consistent.first().tolist() == [True, False, True, True]
    assert max(r["maximum_absolute_error"] for r in records.values()) < 1e-12
    assert source.groupby("race_id").p_ens.sum().gt(1).all()
    assert prepared.groupby("race_id").p_calibrated_q_ens.sum().to_numpy() == pytest.approx(np.ones(4))


@pytest.mark.parametrize("fault", ["future", "failure", "coef", "probability", "missing", "number", "date", "label", "odds", "count"])
def test_invalid_recipe_or_full_field_rejected(fault):
    source, recipes, raw = inputs()
    if fault == "future":
        recipes["2013"]["training_max"] = "2013-01-01"
    elif fault == "failure":
        recipes["2013"]["fits"][m.MODEL]["success"] = False
    elif fault == "coef":
        recipes["2013"]["fits"][m.MODEL]["coefficients"] = [.5]
    elif fault == "probability":
        source.loc[0, "p_calibrated_q_ens"] += .01
        source.loc[1, "p_calibrated_q_ens"] -= .01
    elif fault == "missing":
        raw = raw.iloc[:-1]
    elif fault == "number":
        raw.loc[12, "horse_number"] = 8
    elif fault == "date":
        raw.loc[12, "race_date"] = "2013-01-07"
    elif fault == "label":
        raw.loc[12, "won"] = 0
    elif fault == "odds":
        raw.loc[12, "odds"] += .1
    else:
        recipes["2013"]["training_horses"] -= 1
    with pytest.raises(ValueError):
        m.prepare(source, recipes, raw)


def test_original_fifteen_seed_ensemble_formula():
    source, _, _ = inputs()
    values = source[[*m.KEYS, "odds"]].copy()
    values["pred"] = (source.p_ens*source.odds-1)*100
    checked = m.verify_ensemble(source, [values.copy() for _ in range(15)])
    assert checked["maximum_absolute_error"] < 1e-12 and checked["seeds"] == 15
    with pytest.raises(ValueError, match="Exactly 15"):
        m.verify_ensemble(source, [values])
    changed = values.copy()
    changed.loc[0, "pred"] += 100
    with pytest.raises(ValueError, match="do not reproduce"):
        m.verify_ensemble(source, [changed]+[values.copy() for _ in range(14)])


def test_nine_inclusive_conditions_and_label_independent_selection():
    source, recipes, raw = inputs()
    prepared, _ = m.prepare(source, recipes, raw)
    prepared[f"p_{m.MODEL}"] = .4
    prepared[f"ev_{m.MODEL}"] = 1.2
    before = m.select_bets(prepared, "priceconsistent")
    assert before.policy.nunique() == 9
    assert len(before.loc[before.policy.eq(f"{m.MODEL}__win_ge_040__ev_ge_120")]) == len(prepared)
    prepared.y_win = 0
    prepared.win_return_yen = 9999
    after = m.select_bets(prepared, "priceconsistent")
    assert before[["policy", "race_id", "horse_id"]].equals(after[["policy", "race_id", "horse_id"]])


def test_main_and_sensitivity_accounting_and_empty_cells():
    source, recipes, raw = inputs()
    prepared, _ = m.prepare(source, recipes, raw)
    summary, bets, daily, periods, annual, decision = m.evaluate(prepared, b=50)
    assert summary["cohorts"]["priceconsistent"]["races"] == 3
    assert summary["cohorts"]["alloriginal"]["races"] == 4
    assert len(periods) == 54 and len(annual) == 36 and len(daily) == 63
    assert len(decision["cells"]) == 9 and not decision["any_historical_candidate"]
    assert not bets.loc[bets.cohort.eq("priceconsistent"), "race_id"].eq("201300000003").any()
    for row in summary["cohorts"]["alloriginal"]["policies"]:
        assert row["intervals"] is None and not row["can_support"]
    prepared[f"ev_{m.MODEL}"] = .1
    summary, bets, _, _, _, decision = m.evaluate(prepared, b=20)
    assert bets.empty and not decision["any_historical_candidate"]
    assert all(r["intervals"]["roi"]["undefined_replicates"] == 20 for r in summary["cohorts"]["priceconsistent"]["policies"])


def test_quality_and_frequency_gate():
    source, recipes, raw = inputs()
    prepared, _ = m.prepare(source, recipes, raw)
    q = m.quality(prepared)
    assert q["brier"] == pytest.approx(np.mean((prepared.p_calibrated_q_ens-prepared.y_win)**2))
    full = {"roi": 1.1, "n": 400, "days": 60, "race_coverage": .2, "hit_rate": .25,
            "intervals": {"roi": {"ci": [1.01, 1.2]}}}
    assert m.gate(full, full)["historical_candidate"]
    assert not m.gate(full, dict(full, race_coverage=.09))["historical_candidate"]
