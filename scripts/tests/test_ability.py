"""能力の点数(ability)の小さな確かめ:未来を見ない・相手の後の走が効く・解が正しい・合格の条件。"""

import numpy as np
import pandas as pd

from scripts.stable_base2007 import ability as A


def table(seed=1, races=120, size=8, horses=60):
    g, rows = np.random.default_rng(seed), []
    power = g.normal(0, .5, horses)
    for i in range(races):
        for h in g.choice(horses, size, replace=False):
            rows.append((f"r{i:04d}", f"h{h}", str((pd.Timestamp("2010-01-02") + pd.Timedelta(days=3 * i)).date()), 1600 + 200 * (i % 3), 1 + i % 2, 90 - power[h] + g.normal(0, .3)))
    r = pd.DataFrame(rows, columns=["race_id", "horse_id", "race_date", "distance", "track_code", "finish_time"])
    r["finish_order"] = r.groupby("race_id").finish_time.rank()
    return A.prepared(r.assign(abnormal_code=0, carried_weight=55.0 + g.integers(0, 3, len(r)), age=3.0)), power


def test_the_solution_is_the_ridge_with_a_free_level_for_each_race():
    r, _ = table()
    x, blocks = A.design(r, "wide")
    held = np.concatenate([np.full(n, A.START.get(k, A.LOOSE)) for k, n in blocks])
    code, y, w = pd.factorize(r.race_id)[0], r.gap.to_numpy(float), np.linspace(.2, 1, len(r))
    got = A.solve(x, y, code, w, held, np.zeros(x.shape[1]), True, tolerance=1e-20)
    full = np.column_stack([x.toarray(), np.eye(code.max() + 1)[code]])
    want = np.linalg.solve((full.T * w) @ full + np.diag(np.r_[held, np.zeros(code.max() + 1)]), full.T @ (w * y))
    assert np.allclose(got, want[:x.shape[1]], atol=1e-4)


def test_nothing_later_than_seven_days_before_is_read():
    r, _ = table()
    d = r.day.max() - 60
    for arm in A.ARMS:
        a = A.scores(r, arm, A.START, [d - d % 3 + r.day.min() % 3])
        d0 = r.day[np.isfinite(a)].iloc[0]
        late, early = r.copy(), r.copy()
        late.loc[late.day > d0 - A.LAG, "gap"] = 99.0
        early.loc[early.day <= d0 - A.LAG, "gap"] *= 3
        k = np.isfinite(a)
        assert np.array_equal(a[k], A.scores(late, arm, A.START, [d0])[k]) and not np.allclose(a[k], A.scores(early, arm, A.START, [d0])[k])


def test_a_rival_who_does_well_later_lifts_the_horse_only_when_races_have_levels():
    row = lambda race, day, *h: [(race, n, day, 1600, 1, t, i + 1.0) for i, (n, t) in enumerate(h)]  # noqa: E731
    def score(arm, rival):
        z = [*row("a", "2010-01-01", ("x", 95.0), ("riv", 95.5)), *row("b", "2010-02-01", ("riv", 95.0), ("o", 95.0 + rival)), *row("c", "2010-03-01", ("x", 95.0), ("n", 96.0))]
        r = pd.DataFrame(z, columns=["race_id", "horse_id", "race_date", "distance", "track_code", "finish_time", "finish_order"])
        r = A.prepared(r.assign(abnormal_code=0, carried_weight=55.0, age=3.0))
        s = A.scores(r, arm, A.START, [r.day.max()])
        return s[r.race_id.eq("c") & r.horse_id.eq("x")][0]
    assert score("plain", 2.0) > score("plain", .1) + 1e-3 and np.isclose(score("own", 2.0), score("own", .1), atol=1e-4)


def test_it_recovers_the_power():
    r, power = table(races=300)
    d = r.day.max()
    s = A.scores(r, "plain", A.START, [d])
    k = np.isfinite(s)
    assert np.corrcoef(s[k], power[r.horse_id[k].str[1:].astype(int)])[0, 1] > .8 and A.fit_of(r, s) > .3


def test_the_weights_are_the_maximum_and_nothing_is_added_without_them():
    from scripts.stable_base2007 import ability_measure as M
    g, n = np.random.default_rng(3), 4000
    q = pd.DataFrame({"race_id": np.repeat(np.arange(n // 8), 8).astype(str)})
    x, base = g.normal(size=n), g.uniform(.02, .3, (n, 3))
    z = np.log(base[:, 0]) + .5 * x + g.gumbel(size=n)
    rank = pd.Series(-z).groupby(q.race_id).rank().to_numpy()
    q["win"], q["top3"] = (rank == 1).astype(int), (rank <= 3).astype(int)
    x = x - pd.Series(x).groupby(q.race_id).transform("mean").to_numpy()
    w, p = M.learned(q, base, x)
    assert abs(w[1] - .5) < .1 and abs(w[0]) < .15 and p[1] > .2
    assert not M.added(q, base, x, (np.zeros(2), np.zeros(2))).any() and M.added(q, base, None, M.learned(q, base, None)).shape == (n, 2)


def test_every_condition_can_stop_it():
    import copy

    from scripts.stable_base2007 import ability_measure as M
    v = lambda d=-.003, c=(-.004, -.002): {m: {"delta": d, "ci95": list(c)} for m in M.R.METRICS}  # noqa: E731
    own, years, bad = {k: v() for k in ("versus_base", "turf", "dirt")}, {str(y): v() for y in range(2022, 2026)}, v(.001, (.0001, .002))
    good = [own, copy.deepcopy(own), years, v(), v(), v()]
    assert M.passes(*good)
    edge = v(-.003, (-.006, -.0001))  # passes at 95% but not at the wider interval
    for i, change in ((0, {"versus_base": edge}), (0, {"dirt": bad}), (1, {"versus_base": bad}), (2, {"2022": bad, "2023": bad}), (3, bad), (4, bad), (5, bad)):
        z = copy.deepcopy(good)
        z[i].update(change)
        assert not M.passes(*z)
