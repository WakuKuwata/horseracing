import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frames as W  # noqa: E402

PANEL = Path(__file__).resolve().parents[3] / "artifacts/roi_loop/winplace/panel.parquet"


def _toy() -> pd.DataFrame:
    n = 6
    d = pd.DataFrame({"race_id": "202001010101", "horse_number": range(1, n + 1), "race_date": pd.Timestamp("2020-01-05"),
                      "year": 2020, "jump": False, "started": True, "tyb_cancelled": False, "t10_lead": 60.0, "tyb_lead": 17.0,
                      "hjc_win_n": 1, "hjc_place_n": 2})
    for tp in W.TPS:
        d[f"{tp}_win"], d[f"{tp}_place"] = np.arange(2.0, 2 + n), np.arange(1.1, 1.1 + n)
    d["res_win"] = [250.0] + [0.0] * (n - 1)
    d["res_place"] = [120.0, 180.0] + [0.0] * (n - 2)
    return d


def _bet(kind="win", no=1, rid="202001010101"):
    return pd.DataFrame({"race_id": [rid], "horse_number": [no], "kind": [kind], "stake": [100]})


def test_universe_needs_no_result_columns():
    for tp in W.TPS:
        u = W.universe(_toy()[W.COMMON + W.DECISION[tp]], tp)
        assert len(u) == 6 and np.isclose(u.qw.sum(), 1) and np.isclose(u.qp.sum(), 1)
        assert not set(W.RESULT) & set(u.columns)


def test_horse_scratched_after_the_decision_stays_in_the_universe_and_is_refunded():
    d = _toy()
    d.loc[2, "started"] = False
    assert len(W.universe(d, "prev")) == 6
    s = W.settle(d, pd.DataFrame({"race_id": "202001010101", "horse_number": [1, 2, 3, 4], "kind": ["win", "place", "win", "win"],
                                  "stake": [100, 200, 100, 100]}))
    assert s.status.tolist() == ["valid", "valid", "refund", "valid"]
    assert s.paid.tolist() == [250.0, 360.0, 0.0, 0.0] and s.cost.sum() == 400 and s.refund_yen.sum() == 100


@pytest.mark.parametrize("col,val", [("t10_place", np.nan), ("t10_win", np.nan), ("t10_win", 0.0), ("t10_lead", 10.0)])
def test_one_bad_horse_drops_the_whole_race(col, val):
    d = _toy()
    d.loc[1, col] = val
    assert W.universe(d, "t10").empty
    assert len(W.universe(d, "prev")) == 6


def test_capture_time_must_be_one_per_race_and_the_cancel_flag_is_ignored():
    d = _toy()
    assert W.universe(d.assign(tyb_lead=60.0), "tyb").empty
    d.loc[0, "tyb_cancelled"] = True
    assert len(W.universe(d, "tyb")) == 6
    d.loc[0, "tyb_lead"] = 18.0
    assert W.universe(d, "tyb").empty


def test_no_sale_refund_and_unknown_are_different():
    d = _toy().assign(res_place=np.nan, hjc_place_n=0)
    s = W.settle(d, _bet("place"))
    assert s.status.tolist() == ["no_sale"] and s.cost.sum() == 0 and s.refund_yen.sum() == 0
    with pytest.raises(ValueError, match="RESULT_UNKNOWN"):
        W.settle(_toy().assign(hjc_win_n=np.nan), _bet())
    with pytest.raises(ValueError, match="RESULT_UNKNOWN"):
        W.settle(_toy().assign(res_win=np.nan), _bet())
    with pytest.raises(ValueError, match="BET_NOT_IN_PANEL"):
        W.settle(_toy(), _bet(rid="x"))


@pytest.mark.skipif(not PANEL.exists(), reason="過去の表が無い")
@pytest.mark.parametrize("tp", W.TPS)
def test_destroying_results_does_not_change_the_universe(tp):
    h = pd.read_parquet(PANEL)
    h = h[h.year.isin([2003, 2020])].reset_index(drop=True)
    want = W.universe(h, tp)
    rng = np.random.default_rng(1)
    x = h.copy()
    for c in [*W.RESULT, *[f"{o}_{k}" for o in W.TPS if o != tp for k in ("win", "place")]]:
        x[c] = np.nan if c.startswith("fin") else x[c].to_numpy()[rng.permutation(len(x))]
    pd.testing.assert_frame_equal(want, W.universe(x, tp))
