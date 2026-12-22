import numpy as np
import pandas as pd

from scripts.stable_base2007 import place_stage as P


def _table(races=14, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(races):
        n = 6 if r % 4 == 0 else 10
        p = rng.dirichlet(np.ones(n) * 4)
        order = rng.permutation(n)
        top2 = P.S.keep_sum(np.clip(1 - (1 - p) ** 2, 1e-6, None), np.zeros(n), pd.Series({0: 2.0}))
        top3 = P.S.keep_sum(np.clip(1 - (1 - p) ** 3, 1e-6, None), np.zeros(n), pd.Series({0: 3.0}))
        for i in range(n):
            rows.append({"race_date": f"2024-{1 + r % 12:02d}-06", "race_id": f"r{r:02d}", "horse_id": f"h{r}-{i}",
                         "horse_number": i + 1, "track": "turf" if r % 2 else "dirt", "win": int(order[0] == i),
                         "top2": int(i in order[:2]), "top3": int(i in order[: 2 if n < 8 else 3]),
                         "new_win_probability": p[i], "new_top2_probability": top2[i],
                         "new_top3_probability": top2[i] if n < 8 else top3[i]})
    t = pd.DataFrame(rows)
    t["half"] = [P.R.half_of(d) for d in t.race_date]
    return t


def _adds(t, seed=2, size=0.1):
    rng = np.random.default_rng(seed)
    out = {k: rng.normal(size=len(t)) * size for k in ("win", "top2", "top3")}
    s = pd.Series(out["win"])
    out["win"] = (s - s.groupby(t.race_id).transform("mean")).to_numpy()
    return out


def test_without_the_place_scores_it_is_v34():
    t = _table()
    now, cand, counts = P.move(t, "new_", _adds(t), {"top2": P.NOW, "top3": P.NOW})
    assert np.abs(now - cand).max() < 1e-12
    assert all(abs(v["delta"]) < 1e-12 for v in P.compare(t, now, cand)[0].values())


def test_win_stays_sums_and_order_hold_and_small_fields_keep_one_place_value():
    t = _table()
    now, cand, counts = P.move(t, "new_", _adds(t), {"top2": {"a": 0.2, "b": 1.0}, "top3": {"a": 0.0, "b": 0.6}})
    assert np.array_equal(now[:, 0], cand[:, 0]) and np.abs(now[:, 1:] - cand[:, 1:]).max() > 0.003
    assert np.abs((pd.DataFrame(cand).groupby(t.race_id).sum() - pd.DataFrame(now).groupby(t.race_id).sum()).to_numpy()).max() < 1e-7
    assert (cand[:, 0] <= cand[:, 1]).all() and (cand[:, 1] <= cand[:, 2]).all()
    small = t.groupby("race_id").win.transform("size").lt(8).to_numpy()
    assert small.any() and np.array_equal(cand[small, 1], cand[small, 2])


def test_a_race_whose_order_breaks_goes_back_to_v34():
    t = _table()
    add = _adds(t)
    add["top3"] = add["top3"] * 60
    now, cand, counts = P.move(t, "new_", add, {"top2": P.NOW, "top3": {"a": 0.8, "b": 1.0}})
    assert counts["races_kept_as_now"] > 0
    assert (cand[:, 1] <= cand[:, 2]).all()


def test_the_search_agrees_with_the_final_form_and_finds_a_real_signal():
    t = _table(races=300)
    add = {k: np.zeros(len(t)) for k in ("win", "top2", "top3")}
    add["top2"] = (t.top2 - 0.2).to_numpy() * 0.5
    add["top3"] = (t.top3 - 0.3).to_numpy() * 0.5
    everything = np.ones(len(t), bool)
    found = P.search(t, "new_", add, everything)
    assert P.best(found, "top2")["b"] == max(P.GRID_B)
    small = {"top2": {"a": 0.0, "b": 0.2}, "top3": {"a": 0.0, "b": 0.2}}
    _, cand, counts = P.move(t, "new_", add, small)
    y = t.top2.to_numpy(float)
    loss = -(y * np.log(cand[:, 1]) + (1 - y) * np.log(1 - cand[:, 1])).mean()
    if counts["races_kept_as_now"] == 0:
        assert abs(loss - found[("top2", 0.0, 0.2)]) < 1e-6


def test_registered_verdict_needs_both_places_and_no_surface_harm():
    from scripts.stable_base2007 import place_stage_registered as Q

    win, top2, top3 = P.R.METRICS
    zero, good, bad = {"ci95": [0.0, 0.0]}, {"ci95": [-0.002, -0.001]}, {"ci95": [0.001, 0.002]}
    ok = {win: zero, top2: good, top3: good}
    assert Q.verdict(ok, {"turf": ok, "dirt": ok}) == "ADDS"
    assert Q.verdict({**ok, top3: {"ci95": [-0.002, 0.0]}}, {"turf": ok, "dirt": ok}) == "NOT_ADDED"
    assert Q.verdict(ok, {"turf": ok, "dirt": {**ok, top2: bad}}) == "NOT_ADDED"
