from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1]/"roi_explore/highhit_price_20261107/run.py"
SPEC = importlib.util.spec_from_file_location("highhit_price_metrics", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def inputs():
    rows, prices = [], []
    for i, date in enumerate(("2021-01-01", "2021-01-02", "2025-01-01", "2025-01-02")):
        race = f"2021{i:08d}"
        p = [.4, .3, .2, .04, .03, .03]
        odds = [3, 4, 6, 30, 40, 40]
        for index in range(6):
            number = index+1
            y = int(index == i % 2)
            rows.append({"race_id": race, "horse_id": str(number), "horse_number": number,
                         "race_date": date, "n": 6, "p_win": p[index], "p_top2": p[index]*2,
                         "p_top3": [.9, .8, .7, .2, .2, .2][index], "p_place": p[index]*2,
                         "y_win": y, "y_top2": int(index < 2), "y_top3": int(index < 3),
                         "y_place": int(index < 2), "official_pair_eligible": False,
                         "win_return_yen": odds[index]*100*y, "place_return_yen": np.nan})
            prices.append({"race_id": race, "horse_id": str(number), "horse_number": number,
                           "race_date": date, "entry_status": "started", "closing_win_odds": str(odds[index])})
    return pd.DataFrame(rows), pd.DataFrame(prices)


def test_all_horse_price_join_and_settlement():
    source, prices = inputs()
    frame = m.prepare(source, prices)
    assert len(frame) == 24
    assert frame.ev.iloc[0] == pytest.approx(1.2)
    assert frame.loc[frame.horse_number.eq(3), "closing_win_odds"].eq(6).all()


@pytest.mark.parametrize("fault", ["missing", "duplicate", "number", "date", "nan", "settlement"])
def test_invalid_whole_field_and_price_lineage_rejected(fault):
    source, prices = inputs()
    if fault == "missing":
        prices = prices.iloc[1:]
    elif fault == "duplicate":
        prices = pd.concat([prices, prices.iloc[:1]], ignore_index=True)
    elif fault == "number":
        prices.loc[0, "horse_number"] = 8
    elif fault == "date":
        prices.loc[0, "race_date"] = "2022-01-01"
    elif fault == "nan":
        prices.loc[2, "closing_win_odds"] = None
    else:
        source.loc[0, "win_return_yen"] += 10
    with pytest.raises(ValueError):
        m.prepare(source, prices)


def test_fixed_nine_selectors_and_inclusive_boundaries():
    source, prices = inputs()
    frame = m.prepare(source, prices)
    frame["ev"] = 1.2
    bets = m.select_bets(frame)
    assert len(list(m.selectors())) == 9
    assert bets.policy.nunique() == 9
    assert len(bets.loc[bets.policy.eq("win_ge_040__ev_ge_120")]) == 4
    assert len(bets.loc[bets.policy.eq("win_ge_020__ev_ge_120")]) == 12


def test_payout_and_outcome_do_not_change_selection():
    source, prices = inputs()
    frame = m.prepare(source, prices)
    before = m.select_bets(frame)
    frame["y_win"] = 0
    frame["win_return_yen"] = 99999
    after = m.select_bets(frame)
    assert before[["policy", "race_id", "horse_id"]].equals(after[["policy", "race_id", "horse_id"]])


def test_all_periods_annual_and_exact_accounting():
    source, prices = inputs()
    prepared = m.prepare(source, prices)
    result, bets, daily, periods, annual, decision = m.evaluate(prepared, b=100)
    assert len(result["policies"]) == 9
    assert len(periods) == 27
    assert len(annual) == 18
    assert len(daily) == 36
    policy = next(row for row in result["policies"] if row["policy"] == "win_ge_040__ev_ge_100")
    assert policy["n"] == 4 and policy["hits"] == 2
    assert policy["roi"] == 1.5
    assert policy["max_loss_streak"] == 1
    assert policy["profit_yen"] == 200
    assert not decision["any_historical_candidate"]
    assert not result["can_adopt"] and not decision["can_adopt"]
    assert bets.stake_yen.eq(100).all()


def test_empty_policies_are_retained_with_undefined_intervals():
    source, prices = inputs()
    prepared = m.prepare(source, prices)
    prepared["ev"] = .5
    result, bets, daily, periods, annual, decision = m.evaluate(prepared, b=30)
    assert len(result["policies"]) == 9 and bets.empty
    assert len(daily) == 36 and len(periods) == 27 and len(annual) == 18
    assert all(p["n"] == 0 and p["roi"] is None for p in result["policies"])
    assert all(p["intervals"]["roi"]["undefined_replicates"] == 30 for p in result["policies"])
    assert not decision["any_historical_candidate"]


def test_gate_requires_frequency_recent_and_corrected_interval():
    point = {"roi": 1.2, "n": 400, "days": 60, "race_coverage": .2, "hit_rate": .3,
             "intervals": {"roi": {"ci": [1.01, 1.4]}}}
    assert m.gate(point, point)["historical_candidate"]
    recent = dict(point, race_coverage=.09)
    assert not m.gate(point, recent)["historical_candidate"]
    full = dict(point, intervals={"roi": {"ci": [.99, 1.4]}})
    assert not m.gate(full, point)["historical_candidate"]
