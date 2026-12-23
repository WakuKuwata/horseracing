"""芝とダートで係数を分ける測定(run_split)の、組分け・組ごとの点数・条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import run_split as S
from scripts.stable_base2007.build import BuildError


def test_groups_never_cut_a_race():
    rows = pd.DataFrame({"race_id": np.repeat([str(i) for i in range(400)], 3)})
    track = np.repeat([1, 2], 600)
    assert S.groups(rows, "split", track).tolist() == [0] * 600 + [1] * 600
    g = S.groups(rows, "random", track)
    assert 0.4 < g.mean() < 0.6 and (g == S.groups(rows, "random", track[::-1])).all()
    with pytest.raises(BuildError):
        S.groups(rows, "split", np.r_[2, track[1:]])


def test_each_row_is_scored_with_its_own_group():
    rng, n = np.random.default_rng(1), 40
    t = (rng.normal(size=(n, 8, 3)).astype("float32"), np.ones((n, 8, 3), "float32"), rng.normal(size=(n, 8, 9)).astype("float32"), np.ones((n, 8), "float32"))
    x, g, w = rng.normal(size=(n, 4)), np.arange(n) % 2, [rng.normal(size=4 + 18 + 2 + 6) for _ in range(2)]
    out = S.by_group(w, g, t, x, S.in_blocks)
    for k in (0, 1):
        np.testing.assert_allclose(out[g == k], S.PM.score_of(w[k], t, x)[g == k], rtol=1e-6)
    np.testing.assert_allclose(S.by_group([w[0], w[0]], g, t, x, S.in_blocks), S.PM.score_of(w[0], t, x), rtol=1e-6)


def test_every_condition_can_stop_it():
    v = lambda d=-.003, c=(-.004, -.002): {m: {"delta": d, "ci95": list(c)} for m in S.R.METRICS}  # noqa: E731
    own, years, bad = {k: v() for k in ("versus_base", "turf", "dirt")}, {str(y): v() for y in range(2022, 2026)}, v(.001, (.0001, .002))
    assert S.passes(own, own, years, v()) and S.goes_on(own, v())
    assert not S.goes_on({"versus_base": v(-.0004)}, v()) and not S.goes_on(own, bad)
    for change in (lambda o, r, y, c: o.update(versus_base=bad), lambda o, r, y, c: o.update(turf=bad), lambda o, r, y, c: y.update({"2022": bad, "2023": bad}),
                   lambda o, r, y, c: r.update(versus_base=bad), lambda o, r, y, c: c.update(bad)):
        z = [copy.deepcopy(p) for p in (own, own, years, v())]
        change(*z)
        assert not S.passes(*z)
