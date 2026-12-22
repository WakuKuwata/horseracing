"""SKB の文章を数値にする道具:7 日より新しい走りと今走は読まない・語の当たり方・平均の作り方。"""

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import skb_text as K


def _runs(rows):
    base = {"paddock": "", "leg": "", "gear": "", "race": "", "codes": ""}
    t = pd.DataFrame([{**base, **r} for r in rows])
    t["day"] = pd.to_datetime(t.day)
    return t.sort_values(["horse_id", "day"], kind="stable").reset_index(drop=True)


def test_link_uses_only_runs_at_least_seven_days_old():
    t = _runs([{"horse_id": "b", "day": d} for d in ("2020-01-05", "2020-02-02", "2020-03-01", "2020-03-08")]
              + [{"horse_id": "a", "day": "2020-01-01"}])
    target = pd.DataFrame({"horse_id": ["b", "b", "b", "a", "c"],
                           "race_date": ["2020-03-08", "2020-03-14", "2020-03-15", "2020-01-01", "2020-05-01"]})
    at = K.link(target, t)
    # a = row 0, b = rows 1..4
    assert at.tolist() == [[3, 2, 1], [3, 2, 1], [4, 3, 2], [-1, -1, -1], [-1, -1, -1]]


def test_last_and_mean_ignore_missing_runs():
    values = np.array([[1.0], [np.nan], [4.0]])
    last, mean = K.last_and_mean(values, np.array([[2, 1, 0], [1, 0, -1], [-1, -1, -1]]))
    assert last[:, 0][0] == 4.0 and np.isnan(last[:, 0][1:]).all()
    assert mean[:, 0][:2].tolist() == [2.5, 1.0] and np.isnan(mean[2, 0])


@pytest.mark.parametrize(("race", "name", "value"), [
    ("作例甲、S一息のち流れ込む。", "slow_start", 1), ("作例甲、S一息のち流れ込む。", "slow_gain", 0),
    ("作例甲、S一息のち流れ込む。", "passive", 1), ("作例乙、伸び一息だった。", "slow_gain", 1),
    ("作例丙、好位だが余力なし。", "faded", 1), ("作例丁、踏ん張れず。", "held_on", 0), ("作例戊、バテずに来た。", "held_on", 1),
    ("作例己、中団で詰まる。", "blocked", 1),
])
def test_race_words(race, name, value):
    assert K.item_values(_runs([{"horse_id": "a", "day": "2020-01-01", "race": race}]))[f"skb_r_{name}"].iloc[0] == value


def test_position_is_the_first_one_named_and_pace_is_signed():
    t = _runs([{"horse_id": "a", "day": "2020-01-01", "race": "作例庚、後方のち好位。", "gear": "作例、先行有利。"},
               {"horse_id": "b", "day": "2020-01-01", "race": "作例辛、先手。", "gear": "作例、消耗戦。"},
               {"horse_id": "c", "day": "2020-01-01", "race": "作例壬、伸びず。"}])
    v = K.item_values(t)
    assert v.skb_r_position.tolist()[:2] == [0.85, 0.0] and np.isnan(v.skb_r_position.iloc[2])
    assert v.skb_against_pace.iloc[0] == pytest.approx(0.35) and v.skb_against_pace.iloc[1] == pytest.approx(0.5)


def test_blank_comment_is_unknown_not_zero():
    assert K.item_values(_runs([{"horse_id": "a", "day": "2020-01-01"}])).filter(like="skb_p_").isna().all().all()


def test_ridge_finds_the_piece_of_text_that_wins():
    rng = np.random.default_rng(1)
    word = rng.random(6000) < 0.3
    t = _runs([{"horse_id": f"{i:05d}", "day": "2020-01-01", "race": "鋭く伸びる" if w else "流れ込み"} for i, w in enumerate(word)])
    p = np.full(6000, 0.1)
    y = (rng.random(6000) < np.where(word, 0.2, 0.057)).astype(float)
    s = K.ridge(K.vectors(t), y, p, 10.0).predict(K.vectors(t))
    assert s[word].mean() > s[~word].mean() + 0.5


def test_shuffle_stays_inside_the_race_and_keeps_every_row():
    from scripts.stable_base2007 import skb_measure as M

    race = np.repeat(["r2", "r1", "r3"], [40, 30, 1])
    values = np.arange(71.0)[:, None]
    out = M.shuffle(values, race)[:, 0].astype(int)
    assert sorted(out) == list(range(71)) and (race[out] == race).all() and (out != np.arange(71)).sum() > 50


def _change(delta, low, high):
    return {"delta": delta, "ci95": [low, high]}


def test_the_rule_needs_a_gain_over_the_base_and_over_the_shuffled_columns():
    from scripts.stable_base2007 import skb_measure as M

    good, flat, bad = _change(-0.002, -0.003, -0.001), _change(0.0, -0.001, 0.001), _change(0.002, 0.001, 0.003)
    same = lambda v: dict.fromkeys(M.R.METRICS, v)  # noqa: E731
    own = {"versus_base": same(good), "versus_shuffled": same(good), "turf": same(flat), "dirt": same(good)}
    late = {"versus_base": same(good)}
    assert M.passes(own, late) == list(M.R.METRICS)
    assert M.passes({**own, "versus_shuffled": same(flat)}, late) == []
    assert M.passes({**own, "turf": same(bad)}, late) == []
    assert M.passes(own, {"versus_base": same(bad)}) == []


def test_confirmation_needs_the_old_years_to_be_clear_and_2026_to_point_the_same_way():
    from scripts.stable_base2007 import skb_confirm as F

    clear, toward, away = _change(-0.002, -0.003, -0.001), _change(-0.001, -0.002, 0.001), _change(0.001, -0.001, 0.002)
    same = lambda v: dict.fromkeys(F.R.METRICS, v)  # noqa: E731
    assert F.verdict(same(clear), same(toward)) == "IMPROVES"
    assert F.verdict({**same(clear), "winner_nll": toward}, same(clear)) == "NOT_CONFIRMED"
    assert F.verdict(same(clear), {**same(clear), "top2_bce": away}) == "NOT_CONFIRMED"


def test_direct_score_keeps_the_sums_and_weight_zero_changes_nothing():
    from scripts.stable_base2007 import skb_after as A

    rng = np.random.default_rng(4)
    rows = pd.DataFrame({"race_id": np.repeat(["a", "b"], [9, 12])})
    win = rng.random(21)
    win /= rows.assign(w=win).groupby("race_id").w.transform("sum").to_numpy()
    base = np.column_stack([win, np.clip(win * 1.8, 0, 0.9), np.clip(win * 2.5, 0, 0.95)])
    text = pd.DataFrame({"win": rng.normal(size=21), "top3": rng.normal(size=21)})
    text.iloc[3] = np.nan
    out = A.direct(rows, base, text, 0.5)
    for i in range(3):
        assert np.allclose(rows.assign(p=out[:, i]).groupby("race_id").p.sum(), rows.assign(p=base[:, i]).groupby("race_id").p.sum())
    assert np.abs(out - base).max() > 0.01 and np.allclose(A.direct(rows, base, text, 0.0), base, atol=1e-12)
