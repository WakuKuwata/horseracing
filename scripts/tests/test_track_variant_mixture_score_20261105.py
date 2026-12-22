"""Population, settlement and prior-only transfer contracts for mixture increments."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_mixture_20261105/score.py"
spec = importlib.util.spec_from_file_location("track_variant_mixture_score_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def field():
    rows = []
    for i, day in enumerate(["2021-01-01", "2021-01-02"]):
        for j, p in enumerate([.5, .3, .2]):
            r = dict(race_id=f"20210601010{i+1}", horse_id=f"h{j}", horse_number=j+1,
                     race_date=day, year=2021, eligible=True, complete_results=True,
                     y_win=int(j == 0), y_top2=int(j < 2), y_top3=1,
                     odds=[2.5, 4., 6.][j], won=int(j == 0), payout_yen=250 if j == 0 else 0,
                     race_ok=True, dead_heat=False, q=[.5, .3, .2][j], p_mev=[.5, .3, .2][j])
            for arm in M.ARMS:
                r[f"{arm}_p_win"] = p
                r[f"{arm}_p_top2"] = [.8, .7, .5][j]
                r[f"{arm}_p_top3"] = 1.
            rows.append(r)
    return pd.DataFrame(rows)


def test_outcomes_cannot_change_selection_and_strict_threshold():
    d = field()
    first = M.amounts(d, d.control_p_win, 1.2, "flat100")
    changed = d.assign(y_win=1-d.y_win, won=1-d.won, payout_yen=999999)
    np.testing.assert_array_equal(first, M.amounts(changed, d.control_p_win, 1.2, "flat100"))
    assert first.tolist() == [100, 0, 100, 100, 0, 100]  # .3*4 is exactly threshold; .2*6 > threshold.


def test_budget_uniform_floor_cap_and_deterministic_tie():
    d = pd.DataFrame(dict(race_id=["r"]*12, horse_id=[f"h{i}" for i in range(12)],
                          horse_number=list(range(12, 0, -1)), odds=[20.]*12))
    assert M.amounts(d, np.full(12, .1), 1.2, "budget1000").tolist() == [0, 0]+[100]*10
    d = d.iloc[:3]
    assert M.amounts(d, np.full(3, .4), 1.2, "budget1000").tolist() == [300]*3


def test_incomplete_join_drops_whole_field():
    d = field()
    prices = d.drop(index=0).copy()
    joined, exclusions = M.complete_join(d, prices, kind="closing")
    assert len(joined) == 3 and exclusions == [{"race_id": d.race_id.iloc[0], "reason": "started_field_mismatch"}]


def test_alias_horse_number_rejected_whole_field():
    d = field()
    prices = d.copy()
    prices.loc[0, "horse_number"] = 2
    joined, excluded = M.complete_join(d, prices, kind="closing")
    assert len(joined) == 3 and excluded[0]["reason"] == "horse_number_mismatch"


def test_quote_settlement_does_not_use_placeholder_won():
    d = field().assign(won=False)
    q, excluded = M.complete_join(d, d, kind="quote")
    assert not excluded and len(q) == 6
    result, ledger = M.roi_pair(q, {a: q[f"{a}_p_win"].to_numpy() for a in M.ARMS}, 1., "flat100", bootstrap=False)
    assert result["arms"]["control"]["n_hits"] == 2
    assert ledger.control_return_yen.sum() == 500


def test_official_winners_must_agree_with_frozen_snapshot():
    d = field()
    prices = d.copy()
    prices.loc[0, "payout_yen"] = 0
    prices.loc[1, "payout_yen"] = 500
    joined, excluded = M.complete_join(d, prices, kind="quote")
    assert len(joined) == 3
    assert excluded[0]["reason"] == "official_winner_disagrees_with_frozen_results"


def test_no_bets_is_null_and_undefined_replicates_reported():
    d = field()
    p = {a: d[f"{a}_p_win"].to_numpy() for a in M.ARMS}
    r, _ = M.roi_pair(d, p, 100., "flat100")
    assert r["arms"]["control"]["roi"] is None
    assert r["candidate_minus_control"]["undefined_roi_replicates"] == 4000
    assert r["candidate_minus_control"]["roi_ci9875"] is None
    assert r["candidate_minus_control"]["profit_per_common_race_ci9875"] == [0., 0.]


def test_any_zero_investment_replication_invalidates_roi_interval():
    d = field()
    p = {a: d[f"{a}_p_win"].to_numpy() for a in M.ARMS}
    d.loc[3:, "odds"] = 1.
    r, _ = M.roi_pair(d, p, 1.2, "flat100")
    assert r["arms"]["control"]["roi"] is not None
    assert r["candidate_minus_control"]["undefined_roi_replicates"] > 0
    assert r["candidate_minus_control"]["roi_ci9875"] is None


def test_quality_guard_inputs_and_bootstrap_are_serializable():
    d = field()
    M.validate_mixture(d)
    r = M.accuracy_pair(d)
    assert r["nll_bootstrap"]["ci_low"] == r["nll_bootstrap"]["ci_high"] == 0
    assert all(x == 0 for x in r["differences"].values())
    assert r["arms"]["control"]["heads"]["top3"]["logloss"] < 1e-14


def test_sums_and_duplicate_fields_fail_closed():
    d = field()
    with pytest.raises(ValueError):
        M.validate_mixture(pd.concat([d, d.iloc[:1]]))
    d.loc[0, "candidate_p_win"] = .6
    with pytest.raises(ValueError):
        M.validate_mixture(d)


def test_stack_uses_candidate_itself_and_rejects_future_coefficient():
    d = field()
    co = {"2021": {"plus_prediction": {"fit_through": "2020-12-31", "converged": True,
        "coefficients": {"q": 0., "p_mev": 0., "p_pred_preweight": 1.}}}}
    d["candidate_p_win"] = np.tile([.4, .35, .25], 2)
    result = M.transferred_stack(d, co, "preweight")
    np.testing.assert_allclose(result["candidate"], d.candidate_p_win, atol=1e-15)
    np.testing.assert_allclose(result["control"], d.control_p_win, atol=1e-15)
    co["2021"]["plus_prediction"]["fit_through"] = "2021-01-01"
    with pytest.raises(ValueError):
        M.transferred_stack(d, co, "preweight")


def test_fixed_stack_does_not_silently_fall_back_to_full():
    with pytest.raises(ValueError, match="Explicit preweight/full"):
        M.transferred_stack(field(), {}, "unspecified")


def test_paired_day_draws_preserve_identical_arm_difference():
    d = field()
    p = {arm: d[f"{arm}_p_win"].to_numpy() for arm in M.ARMS}
    report, _ = M.roi_pair(d, p, 1.2, "flat100")
    assert report["candidate_minus_control"]["roi_ci9875"] == [0., 0.]
    assert report["candidate_minus_control"]["profit_per_common_race_ci9875"] == [0., 0.]
    assert M.CONFIG["accuracy_bootstrap"] == {"b": 4000, "seed": 20261105, "alpha": .0125}
    assert M.CONFIG["roi_bootstrap"]["seed"] == 20261105
