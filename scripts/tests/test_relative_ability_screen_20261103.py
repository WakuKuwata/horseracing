import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/relative_ability_screen_20261103/run.py"
spec = importlib.util.spec_from_file_location("relative_ability_screen_run", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def frame():
    d = pd.DataFrame(dict(race_id=["a"] * 4 + ["b"] * 2, horse_id=list("123456"),
                         horse_number=[1, 2, 3, 4, 1, 2], field_size=[4] * 4 + [2] * 2))
    for col in m.relative.AXES:
        d[col] = [0., .5, .5, np.nan, 1., np.nan]
    return d


def test_leave_one_out_missing_singleton_and_average_tie_percentile():
    d = frame()
    actual = m.relative.relative_features(d)
    for col in m.relative.EXTRA[:5]:
        np.testing.assert_allclose(actual[col], [-.5, .25, .25, np.nan, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(actual.career_win_rate_field_rank,
                               [1 / 3, 2.5 / 3, 2.5 / 3, np.nan, 1., np.nan], equal_nan=True)


def test_transform_is_result_odds_independent_and_preserves_input_order_values():
    d = frame().assign(won=[True, False, False, False, False, True], odds=2.)
    original = d.copy(deep=True)
    actual = m.relative.relative_features(d)
    d["won"] = ~d.won
    d["odds"] = [1., 100., 200., 10., 1., 500.]
    pd.testing.assert_frame_equal(actual, m.relative.relative_features(d))
    pd.testing.assert_frame_equal(original.drop(columns=["won", "odds"]), d.drop(columns=["won", "odds"]))
    mixed = d.iloc[[5, 1, 4, 0, 3, 2]]
    actual_mixed = m.relative.relative_features(mixed)
    pd.testing.assert_frame_equal(actual_mixed[["race_id", "horse_id"]], mixed[["race_id", "horse_id"]])
    pd.testing.assert_frame_equal(actual.sort_values("horse_id").reset_index(drop=True),
                                  actual_mixed.sort_values("horse_id").reset_index(drop=True))


def test_incomplete_or_duplicate_fields_are_rejected():
    d = frame()
    with pytest.raises(ValueError, match="complete started"):
        m.relative.relative_features(d.iloc[:-1])
    d.loc[1, "horse_id"] = "1"
    with pytest.raises(ValueError, match="duplicate starter"):
        m.relative.relative_features(d)


def test_existing_77_design_values_remain_bit_identical_with_same_category_maps():
    d = frame()
    for col in m.base.NUM:
        if col not in d:
            d[col] = np.arange(len(d), dtype=float)
    for col in m.base.CAT:
        d[col] = ["x", "y", "x", "y", "x", "y"]
    original = d.copy(deep=True)
    additions = m.relative.relative_features(d)
    for col in m.relative.EXTRA:
        d[col] = additions[col]
    pd.testing.assert_frame_equal(d[original.columns], original)
    maps = m.base.category_maps(original)
    old = m.base.design_matrix(original, maps)
    new = m.models143.design_matrix(d, maps, m.NUM)
    positions = list(range(len(m.base.NUM))) + list(range(len(m.NUM), len(m.FEATURES)))
    np.testing.assert_array_equal(old, new[:, positions])


def test_strict_ev_budget_floor_and_all_no_bet_races_retained():
    d = pd.DataFrame(dict(race_id=["a", "a", "b", "b"], horse_id=["1", "2", "3", "4"],
        horse_number=[1, 2, 1, 2], race_date=["2026-01-01"] * 2 + ["2026-01-02"] * 2,
        year=2026, odds=[2., 4., 2., 8.], won=[True, False, False, True],
        field_size=2, p=[.7, .3, .6, .4]))
    flat, _, _, _ = m.evaluate(d, "flat100")
    budget, _, _, _ = m.evaluate(d, "budget1000")
    assert flat["n_bets"] == 2 and flat["return_yen"] == 1000
    assert budget["stake_yen"] == 2000 and budget["return_yen"] == 10000
    d["p"] = .01
    cash, days, _, _ = m.evaluate(d, "budget1000")
    assert cash["roi"] is None and cash["n_bets"] == 0 and len(days) == 2


def test_original_installed_native_and_three_seed_screen_contract():
    m.assert_original_native()
    assert m.SEEDS == (1, 2, 3) and m.CONFIG["new_fits"] == 24
    assert len(m.FEATURES) == 83 and len(m.relative.EXTRA) == 6
