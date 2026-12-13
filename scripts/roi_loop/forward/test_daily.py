"""forward-v1 の日次の経路(training/.venv/bin/python -m pytest -q scripts/roi_loop/forward/test_daily.py)。

単体は合成データで、照合(研究の行列とビット一致・リーク)は保存庫がある環境だけで動く(数十秒)。
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daily as D  # noqa: E402

HAVE_ARCHIVE = D.ROWS.is_file() and D.MANIFEST.is_file() and (D.J.RAW / "KYI/20261108").is_dir()


def sed_rows(**over):
    base = {"race_id": "202605050101", "race_date_text": "20261114", "track_code": 1.0, "going_code": 21.0,
            "distance": 1600.0, "finish_order": 1.0, "abnormal": 0.0, "odds": 2.0, "horse_number": 1.0}
    rows = []
    for i, (hid, fo, ab, odds) in enumerate(over["horses"]):
        rows.append({**base, "horse_id": hid, "horse_number": float(i + 1), "finish_order": fo, "abnormal": ab, "odds": odds})
    return pd.DataFrame(rows)


def test_age_from_horse_id():
    s = pd.Series(["2023104976", "2019100001", "x"])
    assert D.age_from_id(s, 2026).tolist()[:2] == [3.0, 7.0]
    assert np.isnan(D.age_from_id(s, 2026).iloc[2])


def test_history_rows_status_q_and_completeness():
    sed = sed_rows(horses=[("2022100001", 1.0, 0.0, 2.0), ("2022100002", 2.0, 0.0, 4.0),
                           ("2022100003", 0.0, 3.0, 8.0), ("2022100004", 0.0, 1.0, 0.0)])
    prior = pd.DataFrame({"horse_id": ["2022100001", "2022100001"]})
    out = D.history_rows_from_sed(sed, prior, pd.Series(dtype=float)).set_index("horse_id")
    assert "2022100004" not in out.index  # 取消は出走していない
    assert out.loc["2022100003", "result_status"] == "stopped" and np.isnan(out.loc["2022100003", "finish_order"])
    inv = np.array([1 / 2, 1 / 4, 1 / 8])
    assert np.allclose(out.q.sort_index().to_numpy(), inv / inv.sum())  # 出走 3 頭で正規化
    assert not out.complete_results.any()  # 中止がいれば結果完全ではない(研究の定義)
    assert out.loc["2022100001", "career_starts"] == 2.0 and out.loc["2022100002", "career_starts"] == 0.0
    assert out.won.sum() == 1 and out.loc["2022100001", "won"]
    assert (out.race_date == "2026-11-14").all() and (out.going == "稍").all() and (out.dist_band == "mile").all()


def test_jump_races_never_become_history():
    sed = sed_rows(horses=[("2022100001", 1.0, 0.0, 2.0)]).assign(track_code=3.0)
    assert D.history_rows_from_sed(sed, pd.DataFrame({"horse_id": []}), pd.Series(dtype=float)).empty


def test_model_matrix_uses_frozen_category_codes():
    man = {"features": {"main": {"columns": ["sex", "age"], "dtypes": {"sex": "int8", "age": "float64"}}},
           "category_maps": {"sex": ["セ", "牝", "牡"]}}
    x = D.model_matrix(pd.DataFrame({"sex": ["牡", "牝", None], "age": [3.0, 4.0, 5.0]}), "main", man)
    assert x.sex.tolist() == [2, 1, -1]  # 1 日分に牡しかいなくても番号は凍結した辞書順
    assert list(x.columns) == ["sex", "age"]


@pytest.mark.skipif(not HAVE_ARCHIVE, reason="研究の保存庫がない")
def test_parity_with_research_matrix_and_raw_scores():
    rep = D.parity(dt.date(2026, 11, 8))
    assert rep["research_rows_missing_in_daily"] == 0
    for arm in ("main", "sub"):
        assert rep[f"{arm}_columns_differing"] == {} and rep[f"{arm}_raw_bit_equal"]


@pytest.mark.skipif(not HAVE_ARCHIVE, reason="研究の保存庫がない")
def test_parity_when_history_is_rebuilt_from_sed():
    rep = D.parity(dt.date(2026, 11, 8), cut_history=dt.date(2026, 9, 1))
    assert rep["main_columns_differing"] == {} and rep["main_raw_bit_equal"]


@pytest.mark.skipif(not HAVE_ARCHIVE, reason="研究の保存庫がない")
def test_history_after_the_lag_does_not_move_features():
    assert D.leak_check(dt.date(2026, 11, 8))["features_identical"]
