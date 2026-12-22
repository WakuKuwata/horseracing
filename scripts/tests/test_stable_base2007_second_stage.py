import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import market_gap, second_stage
from scripts.stable_base2007 import second_stage_confirm as confirm

HEADS = second_stage.HEADS


def _material(halves=("2025-01", "2025-07", "2026-01"), races=260, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for h, half in enumerate(halves):
        for r in range(races):
            x = rng.normal(size=8)
            base = rng.normal(size=8) * 0.3
            order = np.argsort(-(x + base + rng.gumbel(size=8)))
            p = np.exp(base) / np.exp(base).sum()
            for i in range(8):
                rows.append({"race_date": f"{half}-10", "race_id": f"{h}{r:04d}", "horse_id": f"{h}-{r}-{i}",
                             "horse_number": i + 1, "half": half, "x": x[i], "venue_code": f"0{r % 3 + 1}",
                             "log_p": np.log(p[i]), "win": int(order[0] == i), "top2": int(i in order[:2]),
                             "top3": int(i in order[:3])})
    return pd.DataFrame(rows)


def test_parameters_are_the_confirmed_ones():
    assert second_stage.ROUNDS == confirm.CANDIDATE["rounds"]
    assert {k: v for k, v in second_stage.PARAMS.items() if k != "num_threads"} == confirm.CANDIDATE["params"]
    assert list(second_stage.CATEGORIES) == market_gap.SMALL_CATS and second_stage.HEADS == tuple(confirm.HEADS)


def test_fit_and_scores_equal_the_verification_tool():
    data = _material()
    columns = ["x", "venue_code"]
    _, expected = market_gap.second_stage(data, columns, "outcome", second_stage.ROUNDS)
    target = data.half.eq("2026-01")
    model = second_stage.fit(data.loc[~target], columns)
    got, unseen = second_stage.scores(model, data.loc[target], columns)
    assert np.array_equal(got.to_numpy(), expected[target].to_numpy()) and max(unseen.values()) == 0
    one_day = data.loc[target & data.race_id.isin(data.race_id[target].unique()[:7])]
    part, _ = second_stage.scores(model, one_day, columns)
    assert np.array_equal(part.to_numpy(), expected[one_day.index].to_numpy())


def test_a_changed_category_format_is_refused():
    data = _material()
    model = second_stage.fit(data.loc[data.half.ne("2026-01")], ["x", "venue_code"])
    other = data.loc[data.half.eq("2026-01")].assign(venue_code=lambda f: f.venue_code.str.lstrip("0"))
    with pytest.raises(Exception, match="SECOND_STAGE_CATEGORY_FORMAT"):
        second_stage.scores(model, other, ["x", "venue_code"])


def _values(races=40, seed=2, field=6):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(races):
        strength = rng.normal(size=field)
        p = np.exp(strength) / np.exp(strength).sum()
        top2 = second_stage.keep_sum(np.clip(1.8 * p, 1e-6, 0.97), np.zeros(field), pd.Series({0.0: 2.0}))
        top3 = second_stage.keep_sum(np.clip(2.5 * p, 1e-6, 0.98), np.zeros(field), pd.Series({0.0: 3.0}))
        for i in range(field):
            rows.append({"race_id": f"r{r:03d}", HEADS[0]: p[i], HEADS[1]: max(top2[i], p[i]),
                         HEADS[2]: max(top3[i], top2[i], p[i]), "s": strength[i] + rng.normal() * 0.5})
    out = pd.DataFrame(rows)
    out["s"] = out.s - out.groupby("race_id").s.transform("mean")
    return out


WEIGHTS = {HEADS[0]: 1.0, HEADS[1]: 0.8, HEADS[2]: 0.8}


def test_apply_keeps_the_sums_and_the_order():
    values = _values()
    out, stats = second_stage.apply(values, values.s, WEIGHTS)
    for head in HEADS:
        assert np.allclose(out[head].groupby(values.race_id).sum(), values[head].groupby(values.race_id).sum(), atol=1e-12)
    assert (out[HEADS[0]] <= out[HEADS[1]] + 1e-12).all() and (out[HEADS[1]] <= out[HEADS[2]] + 1e-12).all()
    assert stats["races"] == 40 and not np.allclose(out[HEADS[0]], values[HEADS[0]])
    again, _ = second_stage.apply(values, values.s, WEIGHTS)
    assert again.equals(out)


def test_zero_weight_or_zero_score_returns_the_parent():
    values = _values()
    zero = dict.fromkeys(HEADS, 0.0)
    for out, _ in (second_stage.apply(values, values.s, zero), second_stage.apply(values, np.zeros(len(values)), WEIGHTS)):
        assert np.array_equal(out[list(HEADS)].to_numpy(), values[list(HEADS)].to_numpy())  # bit for bit
    one = values.s.where(values.race_id.ne("r000"), 0.0)  # one race without a shift keeps its values, the others move
    out, _ = second_stage.apply(values, one, WEIGHTS)
    same = (out[list(HEADS)].to_numpy() == values[list(HEADS)].to_numpy()).all(axis=1)
    assert same[values.race_id.eq("r000")].all() and not same[values.race_id.ne("r000")].all()


def test_the_unnormalised_form_is_the_verified_one():
    values = _values()
    data = values.rename(columns={}).assign(half="2026-01", race_date="2026-01-10", horse_id="h",
                                            horse_number=values.groupby("race_id").cumcount() + 1,
                                            win=0, top2=0, top3=0)
    data["log_p"] = np.log(data[HEADS[0]])
    expected, weights, _ = confirm.adjust(data, values.s)
    first = {h: w["2026-01"] for h, w in weights.items()}
    out, _ = second_stage.apply(values, values.s, first, keep_sums=False)
    assert np.allclose(out[list(HEADS)], expected[list(HEADS)], atol=1e-14, rtol=0)


def test_certain_values_stay_and_small_fields_work():
    values = _values(races=3, field=3)
    values[HEADS[2]] = 1.0
    values.loc[values.index[0], [HEADS[0], HEADS[1]]] = 0.0
    out, _ = second_stage.apply(values, values.s, WEIGHTS)
    assert (out[HEADS[2]] == 1.0).all() and out.loc[values.index[0], HEADS[0]] == 0.0 and out.loc[values.index[0], HEADS[1]] == 0.0
    for head in HEADS:
        assert np.allclose(out[head].groupby(values.race_id).sum(), values[head].groupby(values.race_id).sum(), atol=1e-12)


def test_the_result_passes_the_production_checks_exactly():
    values = _values(races=60, field=18, seed=9)
    out, _ = second_stage.apply(values, values.s * 3, WEIGHTS)
    assert (out[HEADS[0]] <= out[HEADS[1]]).all() and (out[HEADS[1]] <= out[HEADS[2]]).all()      # no tolerance
    assert (out.to_numpy() >= 0).all() and (out.to_numpy() <= 1).all()
    for n, head in enumerate(HEADS, 1):
        assert np.abs(out[head].groupby(values.race_id).sum() - n).max() < 1e-8


def test_a_race_whose_order_breaks_keeps_the_parent():
    values = _values(races=5)
    first = values.race_id.eq("r000")
    values.loc[first, HEADS[1]] = values.loc[first, HEADS[0]]            # top2 == win: any shift apart breaks the order
    score = values.s.where(~first, values.s * 6)
    out, stats = second_stage.apply(values, score, {HEADS[0]: 1.0, HEADS[1]: 0.0, HEADS[2]: 0.0})
    assert stats["races_kept_as_parent"] >= 1
    assert np.array_equal(out.loc[first, list(HEADS)].to_numpy(), values.loc[first, list(HEADS)].to_numpy())
