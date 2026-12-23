"""reads.py・r19.py の計算が、元の実装(run_pool・run_deep)と同じ値になること。架空の値だけを使う。

  live/.venv/bin/python -m pytest scripts/roi_loop/info_screen/test_reads.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r19 as T
import reads as D

RP, RD = T.RP, T.RD


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 60
    there = np.arange(D.RUNS)[None, :] < rng.integers(0, D.RUNS + 1, n)[:, None]
    value = rng.normal(size=(n, D.RUNS, T.M)).astype("float32")
    value[(rng.random(value.shape) < 0.1) | ~there[..., None]] = np.nan
    near = np.where(there[..., None], rng.normal(size=(n, D.RUNS, T.C)), 0).astype("float32")
    monkeypatch.setattr(T, "OUT", tmp_path)
    for k, v in (("value", value), ("near", near), ("today", near[..., :5]), ("there", there)):
        np.save(tmp_path / f"{k}.npy", v)
    known = np.isfinite(value)
    race = np.repeat([f"r{i}" for i in range(10)], 6)
    won = np.tile([1.0, 0, 0, 0, 0, 0], 10)
    p = rng.dirichlet(np.ones(6), 10).ravel()
    return T.Pairs(np.arange(n)), (np.nan_to_num(value), known.astype("float32"), near, there.astype("float32")), RP.winner_loss(p, won, race), rng


def test_same_score_and_share_as_the_original(world):
    p, t, _, rng = world
    w = rng.normal(size=T.HEADS * (T.C + 1 + T.M)) * 0.3
    assert np.allclose(T.score(p, w), RP.predict(w, t), atol=1e-4)
    row, run = np.nonzero(t[3])
    assert np.allclose(T.share(p, w), RD.shares(w, t)[row, run], atol=1e-5)


def test_learns_the_same_weights_as_the_original(world):
    p, t, loss, _ = world
    a, _ = T.pool(p, p.n, loss, 10)
    b = RP.fit(t, np.zeros((p.n, 0)), loss, 10)
    assert np.allclose(T.score(p, a), RP.predict(b, t), atol=2e-3)


def test_only_the_first_horses_are_learned(world):
    p, _, _, _ = world
    q = T.Pairs(np.arange(30))
    loss = RP.winner_loss(np.full(30, 1 / 6), np.tile([1.0, 0, 0, 0, 0, 0], 5), np.repeat(list("abcde"), 6))
    a, b = T.pool(p, 30, loss, 5)[0], T.pool(q, 30, loss, 5)[0]
    assert np.allclose(a, b, atol=2e-3)


def test_rivals_leave_out_the_horse_itself_and_the_last_week():
    r = pd.DataFrame({"horse_id": ["a", "a", "b", "b", "c", "c"], "race_id": ["1", "2", "1", "3", "1", "4"],
                      "day": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-01-01", "2020-02-02", "2020-01-01", "2020-03-01"]).astype("datetime64[ns]"), "idm": [40.0, 50, 40, 60, 40, 70], "beat": [0.0, 0.1, 0, 0.2, 0, 0.3]})
    t = pd.DataFrame({"horse_id": ["a", "a"], "day": pd.to_datetime(["2020-02-09", "2020-03-08"])})
    at, there = D.link(t, r)
    v = D.rivals(t, r, at, there)
    first = [np.flatnonzero(r.race_id.to_numpy()[at[i]] == "1")[0] for i in range(2)]
    assert np.allclose(v[0, first[0]], [2 / 3, 0.2 / 3])  # b の次走だけ(2/2)
    assert np.allclose(v[1, first[1]], [(2 + 3) / 4, 0.5 / 4])  # c の次走(3/1)はちょうど 7 日前


def test_same_loss_and_gradient_as_the_original(world, monkeypatch):
    p, t, loss, rng = world
    w = rng.normal(size=T.HEADS * (T.C + 1 + T.M)) * 0.2
    got = []

    def keep(fun, x, **_):
        got.append(fun(w))
        return type("Result", (), {"x": x, "nit": 0})
    monkeypatch.setattr(T, "minimize", keep)
    monkeypatch.setattr(RP, "minimize", keep)
    T.pool(p, p.n, loss, 10)
    RP.fit(t, np.zeros((p.n, 0)), loss, 10)
    assert np.isclose(got[0][0], got[1][0], rtol=1e-6) and np.allclose(got[0][1], got[1][1], atol=1e-4)
