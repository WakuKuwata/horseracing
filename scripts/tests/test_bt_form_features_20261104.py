"""Whole-field and strict-time contracts for the fixed BT history bundle."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/bt_form_20261104/features.py"
spec = importlib.util.spec_from_file_location("bt_form_features_test", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def raw():
    rows = []
    for i, day in enumerate(["2020-01-01", "2020-01-02", "2020-01-03"]):
        for j, odds in enumerate([2., 3., 6.]):
            rows.append(dict(race_id=f"20200601010{i+1}", horse_id=f"h{j}", horse_number=j+1,
                             race_date=day, field_size=3, odds=odds, finish_order=j+1,
                             result_status="finished"))
    return pd.DataFrame(rows)


def test_opponent_distribution_changes_bt_with_same_own_q_rank_size():
    a, b = np.array([.2, .6, .1, .06, .04]), np.array([.2, .3, .19, .17, .14])
    assert a.sum() == pytest.approx(1.) and b.sum() == pytest.approx(1.)
    assert (a > a[0]).sum() == (b > b[0]).sum() == 1
    x, y = F.expected_rank(1/a)[0], F.expected_rank(1/b)[0]
    assert x == pytest.approx(2.480769230769231)
    assert y == pytest.approx(2.9584036525212993)
    assert abs(y-x) > .4


def test_uniform_market_has_central_reference_and_field_sum():
    np.testing.assert_allclose(F.expected_rank(np.full(5, 10.)), 3.)
    assert F.expected_rank([2., 3., 6.]).sum() == pytest.approx(6.)


def test_whole_price_field_is_dropped_and_cap_is_explicitly_valid():
    h = raw()
    h.loc[0, "odds"] = np.nan
    h.loc[3, "odds"] = 999.9
    obs, ledger = F.build_observations(h)
    assert len(obs) == 6
    assert ledger.reason.iloc[0] == "invalid_whole_field_price"
    assert ledger.reason.iloc[1] == "eligible" and ledger.n_literal_cap999_9.iloc[1] == 1


def test_same_day_and_future_results_prices_cannot_change_target_features():
    h = raw()
    target = pd.DataFrame(dict(race_id=["target"], horse_id=["h0"], race_date=["2020-01-02"]))
    obs, _ = F.build_observations(h)
    expected = F.history_features(obs, target)
    h.loc[h.race_date.ge("2020-01-02"), "odds"] = 100.
    h.loc[h.race_date.ge("2020-01-02"), "finish_order"] = np.tile([3, 2, 1], 2)
    changed, _ = F.build_observations(h)
    pd.testing.assert_frame_equal(expected, F.history_features(changed, target), check_exact=True)
    assert expected[F.EXTRA[-1]].iloc[0] == 1


def test_target_outcomes_and_current_quotes_are_not_read():
    obs, _ = F.build_observations(raw())
    t = raw().iloc[[0, 3, 6]].copy()
    expected = F.history_features(obs, t)
    t["finish_order"] = 99
    t["odds"] = np.nan
    pd.testing.assert_frame_equal(expected, F.history_features(obs, t), check_exact=True)


def test_empty_history_nan_count_and_zero_observation_is_counted():
    h = raw().iloc[:3].copy()
    h["odds"] = 10.
    obs, _ = F.build_observations(h)
    t = pd.DataFrame(dict(race_id=["before", "after", "new"], horse_id=["h1", "h1", "unknown"],
                          race_date=["2019-12-31", "2020-01-02", "2020-01-02"]))
    got = F.history_features(obs, t)
    assert got.loc[0, F.EXTRA[:3]].isna().all() and got.loc[0, F.EXTRA[3]] == 0
    assert got.loc[1, F.EXTRA].tolist() == [0., 0., 0., 1.]
    assert got.loc[2, F.EXTRA[:3]].isna().all() and got.loc[2, F.EXTRA[3]] == 0


def test_shrinkage_recent_five_are_valid_observations():
    obs = pd.DataFrame(dict(race_id=[f"p{i}" for i in range(7)], horse_id=["h"]*7,
                            race_date=pd.date_range("2020-01-01", periods=7), bt_rank_surprise=np.arange(7)/10))
    t = pd.DataFrame(dict(race_id=["later"], horse_id=["h"], race_date=["2020-02-01"]))
    r = F.history_features(obs, t).iloc[0]
    assert r[F.EXTRA[0]] == pytest.approx(.6)
    assert r[F.EXTRA[1]] == pytest.approx(.4)
    assert r[F.EXTRA[2]] == pytest.approx(2.1/12)
    assert r[F.EXTRA[3]] == 7


def test_nonfinisher_is_in_expected_field_but_has_no_own_observation():
    h = raw().iloc[:3].copy()
    h.loc[2, ["result_status", "finish_order"]] = ["stopped", np.nan]
    obs, ledger = F.build_observations(h)
    assert ledger.reason.iloc[0] == "eligible" and len(obs) == 2
    expected = (F.expected_rank(h.odds.to_numpy())[0]-1)/2
    assert obs.bt_rank_surprise.iloc[0] == pytest.approx(expected)


def test_duplicate_number_deadheat_unknown_are_whole_field_exclusions():
    for column, value, reason in [("horse_number", 2, "ambiguous_horse_number"),
                                   ("finish_order", 2, "dead_heat_or_duplicate_finished_rank"),
                                   ("result_status", "unknown", "incomplete_or_unknown_results")]:
        h = raw().iloc[:3].copy()
        h.loc[0, column] = value
        obs, ledger = F.build_observations(h)
        assert obs.empty and ledger.reason.iloc[0] == reason


def test_same_horse_day_fails_before_missing_price_filter():
    h = raw().iloc[:3].copy()
    extra = h.iloc[:1].assign(race_id="another", odds=np.nan)
    with pytest.raises(ValueError, match="same horse"):
        F.build_observations(pd.concat([h, extra], ignore_index=True))


@pytest.mark.parametrize("number", [0., -1., 1.5])
def test_invalid_number_is_not_a_valid_observation(number):
    h = raw().iloc[:3].copy()
    h["horse_number"] = h.horse_number.astype(float)
    h.loc[0, "horse_number"] = number
    obs, ledger = F.build_observations(h)
    assert obs.empty and ledger.reason.iloc[0] == "ambiguous_horse_number"


def test_nullable_unknown_status_drops_whole_field():
    h = raw().iloc[:3].copy()
    h["result_status"] = h.result_status.astype("string")
    h.loc[0, "result_status"] = pd.NA
    obs, ledger = F.build_observations(h)
    assert obs.empty and ledger.reason.iloc[0] == "incomplete_or_unknown_results"
