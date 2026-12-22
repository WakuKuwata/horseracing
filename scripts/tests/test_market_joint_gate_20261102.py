import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[1] / "roi_explore/market_joint_gate_20261102.py"
spec = importlib.util.spec_from_file_location("market_joint_gate", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    return pd.DataFrame(dict(race_id=["a"] * 3, race_date=["2026-10-31"] * 3,
                             odds=[2., 4., 20.], raw_ev=[.9, 1.21, 1.3]))


def test_full_field_mix_matches_independent_softmax_formula():
    d = fixture()
    result = m.selected_frame(d)
    p, o = d.raw_ev.to_numpy() / d.odds.to_numpy(), d.odds.to_numpy()
    q = (1 / o) / (1 / o).sum()
    s = .2785412668821836 * np.log(q) + .7320697007761336 * np.log(p)
    expected = np.exp(s - s.max()) / np.exp(s - s.max()).sum() * o
    np.testing.assert_allclose(result.mixed_ev, expected, atol=1e-12)
    assert not (result.candidate_selected & ~result.raw_selected).any()


def test_current_labels_cannot_affect_selection_and_row_order_does_not_matter():
    d = fixture()
    first = m.selected_frame(d)
    d["payout_yen"], d["won"], d["O_F"] = 999999, True, 999
    later = m.selected_frame(d.iloc[::-1]).sort_index()
    np.testing.assert_array_equal(first.candidate_selected, later.candidate_selected)
    np.testing.assert_allclose(first.mixed_ev, later.mixed_ev, atol=1e-12)


def test_raw_boundary_is_strict_and_source_is_not_mutated():
    d = fixture()
    d.loc[1, "raw_ev"] = 1.2
    expected = d.copy(deep=True)
    result = m.selected_frame(d)
    assert not result.loc[1, "raw_selected"]
    assert not result.loc[1, "candidate_selected"]
    pd.testing.assert_frame_equal(d, expected)
