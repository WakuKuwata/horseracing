"""forward-v1 の判断・精算(training/.venv/bin/python -m pytest -q scripts/roi_loop/forward/test_decide_settle.py)。"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decide as X  # noqa: E402
import settle as S  # noqa: E402

DAY = dt.date(2026, 12, 19)
RID = "202606050101"


def version(hh, mm, rows, sha="a"):
    v = {"receipt_sha": sha + f"{hh:02d}{mm:02d}", "raw_sha256": "x", "raw_path": "", "variant": "intraday",
         "acquired_at": dt.datetime.combine(DAY, dt.time(hh, mm), tzinfo=X.JST)}
    t = pd.DataFrame([{"race_id": RID, "horse_number": float(n), "odds": o, "cancelled": c, "taken_min": tk,
                       "post_min": 600.0, "tyb_weight": 480.0, "tyb_weight_diff": 2.0} for n, o, c, tk in rows])
    return v, t


FULL = [(1, 2.0, False, 585.0), (2, 5.0, False, 585.0), (3, 9.0, False, 585.0)]


def test_first_eligible_version_in_window_wins():
    early = version(9, 25, FULL)      # 発走 35 分前 = 窓の外
    first = version(9, 50, FULL, "b")  # 10 分前
    later = version(9, 55, FULL, "c")
    v, live, why = X.pick([early, first, later], RID, {1, 2, 3})
    assert why == "OK" and v["receipt_sha"] == "b0950"


def test_too_late_and_partial_versions_are_not_used():
    late = version(9, 58, FULL)  # 2 分前 < 3 分
    assert X.pick([late], RID, {1, 2, 3})[2] == "ACQUIRED_TOO_LATE"
    partial = version(9, 50, FULL[:2])  # 部分版(馬が抜けている)
    assert X.pick([partial], RID, {1, 2, 3})[2] == "ROSTER_MISMATCH"


def test_cancelled_horse_is_dropped_and_race_continues():
    rows = [FULL[0], FULL[1], (3, 0.0, True, np.nan)]
    v, live, why = X.pick([version(9, 50, rows)], RID, {1, 2, 3})
    assert why == "OK" and sorted(live.horse_number) == [1.0, 2.0]


def test_stale_or_future_odds_time_is_refused():
    stale = [(n, o, c, 560.0) for n, o, c, _ in FULL]  # 発走 40 分前のオッズ
    assert X.pick([version(9, 50, stale)], RID, {1, 2, 3})[2] == "ODDS_TAKEN_OUTSIDE_WINDOW"
    future = [(n, o, c, 595.0) for n, o, c, _ in FULL]  # 受領 9:50 より後の取得時刻
    assert X.pick([version(9, 50, future)], RID, {1, 2, 3})[2] == "ODDS_TAKEN_AFTER_ACQUISITION"


def test_softmax_matches_plain_formula():
    z = np.array([0.1, -0.4, 1.3])
    assert np.allclose(X.softmax(z), np.exp(z) / np.exp(z).sum(), rtol=0, atol=1e-15)


def write_day(root, decisions):
    d = root / DAY.isoformat()
    d.mkdir(parents=True)
    pd.DataFrame({"race_id": [RID] * 6, "horse_id": list("abcdef"), "horse_number": [1, 2, 3, 4, 5, 6],
                  "f_main": [0.1, -0.2, 0.0, 0.3, -0.1, 0.05]}).to_parquet(d / "f.parquet")
    (d / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in decisions))


def test_settle_refunds_scratched_bets_and_uses_official_payout(tmp_path, monkeypatch):
    write_day(tmp_path, [{"race_id": RID, "status": "OK", "bets_main": [2, 5], "bets_sub": [1]}])
    horses = pd.DataFrame({"race_id": RID, "horse_number": [1, 2, 3, 4, 5, 6],
                           "entry_status": ["started", "started", "started", "started", "cancelled", "started"],
                           "odds": [2.0, 5.0, 9.0, 12.0, np.nan, 20.0], "distance": 1600, "track_type": "芝"})
    pay = pd.DataFrame({"race_id": [RID], "horse_number": [2], "payout_yen": [510.0]})
    monkeypatch.setattr(S.D, "raw_scores", lambda x, arm, man: pd.DataFrame({"f0_1": np.zeros(len(x))}, index=x.index))
    out = S.settle(DAY, out_root=tmp_path, horses=horses, pay=pay)
    assert out["settled_new"] == 1
    row = json.loads((tmp_path / DAY.isoformat() / "settle.jsonl").read_text())
    assert row["B_main"] == [{"horse_number": 2, "refund": False, "payout_yen": 510.0},
                             {"horse_number": 5, "refund": True}]
    assert row["B_sub"] == [{"horse_number": 1, "refund": False, "payout_yen": 0.0}]
    assert row["A"]["status"] == "OK" and row["A"]["n_starters"] == 5  # 取消は採点の出走馬に入れない
    assert row["A"]["nll_market"] > 0 and row["A"]["n_winners"] == 1
    # 2 回目は同じレースを書かない
    assert S.settle(DAY, out_root=tmp_path, horses=horses, pay=pay)["settled_new"] == 0


def test_unsettled_until_payout_exists(tmp_path):
    write_day(tmp_path, [{"race_id": RID, "status": "OK", "bets_main": [1], "bets_sub": []}])
    horses = pd.DataFrame({"race_id": RID, "horse_number": [1], "entry_status": ["started"], "odds": [2.0],
                           "distance": 1600, "track_type": "芝"})
    out = S.settle(DAY, out_root=tmp_path, horses=horses, pay=pd.DataFrame(columns=["race_id", "horse_number", "payout_yen"]))
    assert out["settled_new"] == 0 and out["unsettled"] == 1
