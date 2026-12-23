import numpy as np
import pandas as pd

from scripts.stable_base2007 import carry_measure as M
from scripts.stable_base2007 import market_carry as C


def _data():
    rows = [("a", "2020-01-01", "h1", "j1", 0.5), ("a", "2020-01-01", "h2", "j2", 0.5), ("b", "2020-02-01", "h1", "j2", 0.2), ("b", "2020-02-01", "h2", "j1", 0.8),
            ("c", "2020-02-27", "h1", "j1", 0.5), ("c", "2020-02-27", "h2", "j2", 0.5), ("x", "2020-03-01", "h1", "j1", 0.5), ("x", "2020-03-01", "h2", "j2", 0.5)]
    d = pd.DataFrame(rows, columns=["race_id", "race_date", "horse_id", "jockey_id", "win_probability"])
    return d.assign(trainer_id=d.horse_id, horse_number=[1, 2] * 4), np.array([1.5, 6.0, 4.0, 4.0, 2.0, 3.0, 9.0, 1.2])


def test_gap_is_centred_and_a_race_with_a_missing_price_is_left_out():
    d, odds = _data()
    g = C.gap(d, odds)
    assert np.allclose(g[:2], [np.log(4) / 2, -np.log(4) / 2]) and np.allclose(g[2:4], [np.log(4) / 2, -np.log(4) / 2])
    odds[1] = 0
    assert np.isnan(C.gap(d, odds)[:2]).all() and np.isfinite(C.gap(d, odds)[2:]).all()


def test_columns_use_only_races_a_week_old():
    d, odds = _data()
    f = C.features(d, odds)
    half = np.log(4) / 2
    assert f.loc[:1].isna().all().all()  # nothing before the first race
    assert np.allclose(f.loc[6, ["mc_last", "mc_mean3"]].astype(float), [half, half])
    assert np.isclose(f.mc_trainer[6], 2 * half / 52) and np.isclose(f.mc_jockey[6], 0)  # each jockey rode one of each
    changed = np.r_[odds[:4], 50.0, 1.1, 1.1, 80.0]  # 02-27 is inside the week, 03-01 is the day itself
    moved = d.assign(win_probability=[*d.win_probability[:4], 0.9, 0.1, 0.1, 0.9])
    pd.testing.assert_frame_equal(f.loc[6:], C.features(moved, changed).loc[6:])


def test_direct_weights_recover_a_planted_effect():
    rng = np.random.default_rng(0)
    n, k = 3000, 8
    x = rng.normal(size=(n * k, 4))
    x -= x.reshape(n, k, 4).mean(1).repeat(k, 0)
    p = np.full(n * k, 1 / k)
    true = np.exp(x @ [0.4, 0, 0, 0]).reshape(n, k)
    won = (rng.random((n, 1)) < (true / true.sum(1, keepdims=True)).cumsum(1)).argmax(1)
    y = np.zeros((n, k))
    y[np.arange(n), won] = 1
    race = np.repeat(np.arange(n), k)
    w = M.win_weights(x, p, y.ravel(), race)
    assert abs(w[0] - 0.4) < 0.06 and np.abs(w[1:]).max() < 0.06
