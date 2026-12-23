"""The learned pooling of past runs: gradients, the horse boundary, what an unknown value and the prior do."""

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import run_pool as RP


def _made(races=60, seed=0):
    rng = np.random.default_rng(seed)
    n = races * 6
    there = (np.arange(RP.RUNS) < rng.integers(0, RP.RUNS + 1, n)[:, None]).astype("float32")
    known = (rng.random((n, RP.RUNS, len(RP.ITEMS))) < 0.9).astype("float32") * there[:, :, None]
    value = rng.normal(size=known.shape).astype("float32") * known
    context = rng.normal(size=(n, RP.RUNS, len(RP.CONTEXT))).astype("float32") * there[:, :, None]
    race = np.repeat([f"r{i:03d}" for i in range(races)], 6)
    p = np.full(n, 1 / 6)
    won = (np.arange(n) % 6 == np.repeat(rng.integers(0, 6, races), 6)).astype(float)
    return (value, known, context, there), rng.normal(size=(n, 2)), race, p, won


@pytest.mark.parametrize("kind", ["win", "place"])
@pytest.mark.parametrize("conditional", [True, False])
def test_the_gradient_is_the_slope_of_the_loss(monkeypatch, kind, conditional):
    t, extra, race, p, won = _made()
    seen = {}
    monkeypatch.setattr(RP, "minimize", lambda f, w, **k: seen.update(f=f, w=w) or type("R", (), {"x": w}))
    loss = RP.winner_loss(p, won, race) if kind == "win" else RP.place_loss(np.full(len(p), 0.5), won, race)
    RP.fit(t, extra, loss, 60, conditional=conditional)
    rng = np.random.default_rng(1)
    w, d = seen["w"] + rng.normal(0, 0.1, len(seen["w"])), rng.normal(size=len(seen["w"]))
    if not conditional:  # the closeness weights that are switched off do not move
        off = np.r_[np.zeros(2, bool), np.tile(~np.isin(RP.CONTEXT, ("days", "order")), RP.HEADS), np.zeros(RP.HEADS * (1 + len(RP.ITEMS)), bool)]
        assert np.allclose(seen["f"](seen["w"])[1][off], 0)
        w[off], d[off] = 0, 0
    slope = (seen["f"](w + 1e-3 * d)[0] - seen["f"](w - 1e-3 * d)[0]) / 2e-3
    assert seen["f"](w)[1] @ d == pytest.approx(slope, rel=1e-2)


def test_a_horse_without_runs_or_known_values_scores_zero():
    t, *_ = _made()
    w = RP.start(len(RP.CONTEXT), len(RP.ITEMS)) + np.random.default_rng(2).normal(0, 0.3, RP.HEADS * (len(RP.CONTEXT) + 1 + len(RP.ITEMS)))
    s = RP.predict(w, t)
    empty = t[1].sum((1, 2)) == 0
    assert empty.any() and np.allclose(s[empty], 0) and np.abs(s[~empty]).max() > 0


def test_runs_come_from_the_same_horse_newest_first_and_at_least_a_week_old():
    days = pd.to_datetime(["2021-01-10", "2021-02-10", "2021-03-10", "2021-03-28", "2021-01-05"])
    r = pd.DataFrame({"horse_id": ["a"] * 4 + ["b"], "day": days, "race_id": [f"2021050{i}0101" for i in range(5)], "track_code": 1, "distance": 1600,
                      "level": 40.0, "jockey_id": "j", "trouble": 0.0, "n": 10, **{i: np.arange(5.0) for i in RP.ITEMS}})
    data = pd.DataFrame({"race_id": "202105020101", "horse_id": ["a", "b", "c"], "race_date": "2021-04-01", "track_code": 1, "distance": 1600, "idm": 40.0, "jockey_id": "j"})
    value, known, context, there = RP.tensors(data, r)
    assert there.sum(1).tolist() == [3, 1, 0]  # the run of 28 March is four days old; b's runs never reach into a's
    order = value[0, :3, RP.ITEMS.index("finish")]
    assert (np.diff(order) < 0).all() and known[2].sum() == 0
