from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1]/"roi_explore/highhit_nonlinear_market_20261107/run.py"
SPEC = importlib.util.spec_from_file_location("highhit_nonlinear_market", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def inputs():
    source, raw = [], []
    for year in range(2022, 2027):
        for race in range(2):
            date = f"{year}-01-{5+race:02d}"
            odds = np.array([2., 4., 8., 12., 16., 24.])*(2 if year == 2022 and race == 1 else 1)
            q = (1/odds)/(1/odds).sum()
            ability = [.4, .3, .15, .06, .05, .04]
            for index in range(6):
                row = {"race_id": f"{year}010101{race+1:02d}", "horse_id": str(index+1), "horse_number": index+1,
                       "race_date": date, "year": year, "field_size": 6,
                       "won": int(index == (year-2022+race)%6), "odds": odds[index]}
                source.append({**row, "q": q[index], "p_pred_preweight": ability[index], "p_mev": np.nan})
                raw.append({**row, "race_ok": True, "dead_heat": False})
    source, raw = pd.DataFrame(source), pd.DataFrame(raw)
    population = {"population": {"evaluation_rows": len(source), "evaluation_races": 10, "evaluation_days": 10,
                                  "evaluation_from": "2022-01-05", "evaluation_through": "2026-01-06"}}
    return source, raw, population


def prepared():
    return m.prepare(*inputs())


def test_source_full_fields_price_quality_and_no_mev_feature():
    frame = prepared()
    assert len(frame) == 60 and frame.race_id.nunique() == 10
    assert frame.groupby("race_id").price_consistent.first().eq(False).sum() == 1
    assert frame.loc[~frame.price_consistent, "year"].eq(2022).all()
    assert "p_mev" not in frame.columns
    assert frame.groupby("race_id").q.sum().to_numpy() == pytest.approx(np.ones(10))
    assert frame.win_return_yen.eq(np.round(frame.closing_win_odds*100)*frame.y_win).all()


@pytest.mark.parametrize("fault", ["missing_raw", "price", "teacher", "probability", "population"])
def test_invalid_wholefield_or_identity_is_rejected(fault):
    source, raw, population = inputs()
    if fault == "missing_raw":
        raw = raw.iloc[1:]
    elif fault == "price":
        raw.loc[0, "odds"] += .1
    elif fault == "teacher":
        raw.loc[0, "won"] = 0
    elif fault == "probability":
        source.loc[0, "p_pred_preweight"] = 0
    else:
        population["population"]["evaluation_races"] -= 1
    with pytest.raises(ValueError):
        m.prepare(source, raw, population)


def test_analytic_gradient_matches_finite_difference():
    frame = prepared().iloc[:12]
    starts, codes = m.segments(frame)
    x = frame[list(m.MODELS["nonlinear"])].to_numpy(float)
    x = (x-x.mean(axis=0))/np.where(x.std(axis=0) == 0, 1, x.std(axis=0))
    offset, y = np.log(frame.q.to_numpy()), frame.y_win.to_numpy(float)
    theta = np.array([.05, -.03, .02, .01, -.01])
    _, gradient = m.objective(theta, x, offset, y, starts, codes)
    finite = []
    for j in range(len(theta)):
        delta = np.zeros_like(theta)
        delta[j] = 1e-6
        finite.append((m.objective(theta+delta, x, offset, y, starts, codes)[0]
                       -m.objective(theta-delta, x, offset, y, starts, codes)[0])/2e-6)
    assert gradient == pytest.approx(finite, abs=1e-8, rel=1e-8)


def test_zero_theta_market_offset_race_shift_and_race_weighting():
    frame = prepared().iloc[:12]
    x = frame[list(m.MODELS["linear"])].to_numpy(float)
    starts, codes = m.segments(frame)
    offset = np.log(frame.q.to_numpy())
    p, _ = m.probabilities(np.zeros(2), x, offset, starts, codes)
    shifted, _ = m.probabilities(np.zeros(2), x, offset+np.array([4., -8.])[codes], starts, codes)
    assert p == pytest.approx(frame.q, abs=1e-14)
    assert shifted == pytest.approx(p, abs=1e-14)
    loss, _ = m.objective(np.zeros(2), x, offset, frame.y_win.to_numpy(float), starts, codes)
    assert loss == pytest.approx(-np.log(frame.loc[frame.y_win.eq(1), "q"]).mean())


def test_l2_gradient_and_train_only_population_statistics(monkeypatch):
    frame = prepared().iloc[:12]
    x = frame[list(m.MODELS["linear"])].to_numpy(float)
    starts, codes = m.segments(frame)
    theta = np.array([.2, -.1])
    args = (x, np.log(frame.q.to_numpy()), frame.y_win.to_numpy(float), starts, codes)
    regularized, regularized_gradient = m.objective(theta, *args)
    monkeypatch.setattr(m, "L2", 0.)
    unregularized, gradient = m.objective(theta, *args)
    assert regularized-unregularized == pytest.approx(.01*(theta@theta)/2)
    assert regularized_gradient-gradient == pytest.approx(.01*theta)
    stats = m.feature_statistics(frame)
    assert stats["ddof"] == 0
    assert stats["std"] == pytest.approx(frame[list(m.MODELS["nonlinear"])].std(ddof=0).to_numpy())


def test_future_labels_do_not_change_previous_fit_or_prediction():
    frame = prepared()
    first_predictions, first_models = m.annual_predictions(frame, years=(2024,))
    changed = frame.copy()
    for _, part in changed.loc[changed.year.ge(2024)].groupby("race_id"):
        changed.loc[part.index, "y_win"] = np.roll(part.y_win.to_numpy(), 1)
    second_predictions, second_models = m.annual_predictions(changed, years=(2024,))
    # Exactly four tiny synthetic optimizer calls in this test, no real-input fitting.
    for first, second in zip(first_models, second_models, strict=True):
        assert first["theta"] == second["theta"]
        assert first["mean"] == second["mean"] and first["std"] == second["std"]
        assert first["train_feature_and_teacher_sha256"] == second["train_feature_and_teacher_sha256"]
        assert first["train_through"] < "2024-01-01"
        assert len(first["optimizer"]["projected_gradient"]) == len(first["theta"])
    assert first_models[0]["mean"] == first_models[1]["mean"][:2]
    assert first_models[0]["std"] == first_models[1]["std"][:2]
    assert first_predictions[["p_linear", "p_nonlinear"]].equals(second_predictions[["p_linear", "p_nonlinear"]])


def test_year_boundary_and_incomplete_warmup_are_rejected():
    frame = prepared()
    frame = frame.loc[frame.year.ne(2023)]
    with pytest.raises(ValueError, match="cutoff or warmup"):
        m.annual_predictions(frame, years=(2024,))


def test_zero_variance_feature_scaling_is_recorded():
    frame = prepared()
    frame[["c", "c_squared", "a_times_c"]] = 0.
    stats = m.feature_statistics(frame)
    for j in (1, 2, 3):
        assert stats["zero_std"][j] and stats["std"][j] == 1


def test_all_policies_are_inclusive_and_selection_ignores_outcome():
    frame = prepared().loc[lambda v: v.price_consistent & v.year.ge(2024)].copy()
    frame["p_linear"], frame["p_nonlinear"] = .4, .4
    frame["closing_win_odds"] = 3.
    first = m.select_bets(frame)
    assert first.policy.nunique() == 18
    assert len(first.loc[first.policy.eq("nonlinear__win_ge_040__ev_ge_120")]) == len(frame)
    frame.y_win, frame.win_return_yen = 0, 9999
    second = m.select_bets(frame)
    assert first[["policy", *m.KEYS]].equals(second[["policy", *m.KEYS]])


def test_empty_policies_paired_identity_and_annual_summary():
    frame = prepared().loc[lambda v: v.price_consistent & v.year.ge(2024)].copy()
    frame["p_linear"], frame["p_nonlinear"] = frame.q, frame.q
    summary, bets, daily, periods, annual, nll_days, decision = m.evaluate(frame, b=80)
    assert len(summary["policies"]) == 18 and bets.empty
    assert len(periods) == 54 and len(annual) == 54 and len(daily) == 108 and len(nll_days) == 6
    assert summary["paired_nll"]["difference_nonlinear_minus_linear"] == 0
    assert summary["paired_nll"]["interval"]["ci"] == [0., 0.]
    assert all(row["intervals"]["roi"]["ci"] is None for row in summary["policies"])
    assert not decision["any_historical_candidate"] and not decision["nonlinear_joint_target_supported"]
    assert summary["recent_quality"]["models"]["linear"]["races"] == 4


def test_history_gate_requires_both_periods_and_roi_interval():
    full = {"roi": 1.1, "n": 400, "days": 60, "race_coverage": .2, "hit_rate": .25,
            "intervals": {"roi": {"ci": [1.01, 1.2]}}}
    assert m.gate(full, full)["historical_candidate"]
    recent = copy.deepcopy(full)
    recent["race_coverage"] = .09
    assert not m.gate(full, recent)["historical_candidate"]
