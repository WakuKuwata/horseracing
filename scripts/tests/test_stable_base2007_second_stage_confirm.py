import json

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import second_stage_confirm as confirm

KEYS, HEADS = confirm.KEYS, confirm.HEADS


def _data(halves=("2012-01", "2012-07", "2013-01"), races=40, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for h, half in enumerate(halves):
        for r in range(races):
            strength = rng.normal(size=6)
            p = np.exp(strength) / np.exp(strength).sum()
            order = np.argsort(-(strength + rng.gumbel(size=6)))
            rank = np.empty(6, int)
            rank[order] = np.arange(1, 7)
            for i in range(6):
                rows.append({"race_date": pd.Timestamp(f"{half}-05"), "race_id": f"{h}-{r}",
                             "horse_id": f"h{h}-{r}-{i}", "horse_number": i + 1, "half": half,
                             "win_probability": p[i], "top2_probability": min(0.98, 1.8 * p[i]),
                             "top3_probability": min(0.99, 2.4 * p[i]),
                             "win": int(rank[i] == 1), "top2": int(rank[i] <= 2), "top3": int(rank[i] <= 3),
                             "signal": strength[i]})
    data = pd.DataFrame(rows)
    data["log_p"] = np.log(data.win_probability)
    return data


def test_first_scored_half_uses_the_fixed_first_weights():
    data = _data()
    add = data.signal - data.groupby("race_id").signal.transform("mean")
    out, weights, _ = confirm.adjust(data, add)
    assert weights[HEADS[0]]["2012-01"] == 0.5 and weights[HEADS[1]]["2012-01"] == 0.3
    first = data.half.eq("2012-01")
    score = data.log_p[first] + 0.5 * add[first]
    expected = np.exp(score) / np.exp(score).groupby(data.race_id[first]).transform("sum")
    assert np.allclose(out.loc[out.half.eq("2012-01"), HEADS[0]], expected)


def test_weights_never_look_at_the_half_they_score():
    data = _data()
    add = data.signal - data.groupby("race_id").signal.transform("mean")
    _, before, _ = confirm.adjust(data, add)
    changed = data.copy()
    last = changed.half.eq("2013-01")
    changed.loc[last, ["win", "top2", "top3"]] = changed.loc[last, ["win", "top2", "top3"]].to_numpy()[::-1]
    _, after, _ = confirm.adjust(changed, add)
    assert before == after


def test_zero_stage_leaves_the_base_and_order_is_kept():
    data = _data()
    out, _, crossed = confirm.adjust(data, pd.Series(0.0, index=data.index))
    assert np.allclose(out[HEADS[0]], data.win_probability)
    assert np.allclose(out[HEADS[1]], data.top2_probability) and np.allclose(out[HEADS[2]], data.top3_probability)
    assert crossed == {"win_above_top2": 0, "top2_above_top3": 0}
    add = 3 * (data.signal - data.groupby("race_id").signal.transform("mean"))
    out, _, _ = confirm.adjust(data, add)
    assert (out[HEADS[0]] <= out[HEADS[1]] + 1e-12).all() and (out[HEADS[1]] <= out[HEADS[2]] + 1e-12).all()


def test_unscored_rows_are_left_out():
    data = _data()
    add = (data.signal - data.groupby("race_id").signal.transform("mean")).where(data.half.ne("2012-01"))
    out, weights, _ = confirm.adjust(data, add)
    assert set(out.half) == {"2012-07", "2013-01"} and list(weights[HEADS[0]]) == ["2012-07", "2013-01"]


def test_candidate_is_one_fixed_form_and_a_changed_one_is_refused():
    assert confirm.CANDIDATE["teacher"] == "outcome" and confirm.CANDIDATE["rounds"] == 100
    protocol = {"schema": confirm.SCHEMA, "role": "confirmation", "frozen": False,
                "candidate": {**json.loads(json.dumps(confirm.CANDIDATE)), "rounds": 400}, "sources": {}, "comparisons": 1}
    with pytest.raises(Exception, match="SECOND_STAGE_CANDIDATE_CHANGED"):
        confirm.check(protocol, frozen=False)
    protocol["candidate"] = json.loads(json.dumps(confirm.CANDIDATE))
    protocol["comparisons"] = 2
    with pytest.raises(Exception, match="STAGE1_K"):
        confirm.check(protocol, frozen=False)


def test_inputs_hold_no_price_of_the_same_race():
    columns = confirm.inputs()
    assert len(columns) == len(set(columns)) == 156
    assert not [c for c in columns if any(k in c for k in ("fin_win", "t10_win", "tyb_win", "prev_win", "log_q", "d_fin"))]
