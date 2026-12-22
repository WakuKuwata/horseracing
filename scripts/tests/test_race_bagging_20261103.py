import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/race_bagging_20261103/run.py"
spec = importlib.util.spec_from_file_location("race_bagging_run", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    return pd.DataFrame(dict(race_id=["a", "a", "b", "b"], horse_id=["1", "2", "3", "4"],
        horse_number=[1, 2, 1, 2], race_date=["2026-01-01"] * 2 + ["2026-01-02"] * 2,
        year=[2026] * 4, odds=[2., 4., 2., 8.], won=[True, False, False, True],
        field_size=[2] * 4, p=[.7, .3, .6, .4]))


def test_flat_and_budget_accounting_and_all_races_retained():
    d = fixture()
    point, _, _, _ = m.evaluate(d, "flat100")
    assert point["n_races"] == 2
    assert point["n_bets"] == 2  # strict: .3*4 and .6*2 equal 1.2, excluded
    assert point["return_yen"] == 1000
    assert point["profit_yen"] == 800
    budget, _, _, _ = m.evaluate(d, "budget1000")
    assert budget["n_bets"] == 2
    assert budget["return_yen"] == 10000
    assert budget["stake_yen"] == 2000


def test_complete_group_boundaries_and_future_oof_rejected():
    d = fixture()
    starts, counts = m.base.segments(d.race_id)
    np.testing.assert_array_equal(starts, [0, 2])
    np.testing.assert_array_equal(counts, [2, 2])
    oof = d[["race_id", "horse_id"]].assign(p_oof=.1, oof_train_through=2026)
    with pytest.raises(ValueError, match="strictly past"):
        m.models143.training_weights(d, oof)


def test_training_weights_do_not_read_current_results():
    d = fixture()
    oof = d[["race_id", "horse_id"]].assign(p_oof=.1, oof_train_through=2025)
    first, info = m.models143.training_weights(d, oof)
    d["won"] = ~d.won
    later, info2 = m.models143.training_weights(d, oof)
    np.testing.assert_array_equal(first, later)
    assert info["vector_sha256"] == info2["vector_sha256"]


def test_evaluation_does_not_mutate_source_and_cash_zero_is_retained():
    d = fixture()
    d["p"] = .01
    source = d.copy(deep=True)
    point, days, _, _ = m.evaluate(d, "budget1000")
    pd.testing.assert_frame_equal(d, source)
    assert len(days) == 2
    assert point["n_bets"] == 0 and point["roi"] is None
