import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import second_stage_registered as R


def _table(races=12, field=9, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(races):
        p = rng.dirichlet(np.ones(field) * 4)
        order = rng.permutation(field)
        for i in range(field):
            rows.append({"race_date": f"2024-{1 + r % 12:02d}-06", "race_id": f"r{r}", "horse_id": f"h{r}-{i}",
                         "horse_number": i + 1, "track": "turf" if r % 2 else "dirt", "win": int(order[0] == i),
                         "top2": int(i in order[:2]), "top3": int(i in order[:3]),
                         **{f"{arm}_{h}": v for arm in ("new", "old")
                            for h, v in zip(R.HEADS, (p[i], 1 - (1 - p[i]) ** 2, 1 - (1 - p[i]) ** 3), strict=True)}})
    t = pd.DataFrame(rows)
    t["half"] = [R.half_of(d) for d in t.race_date]
    return t


def test_half_of():
    assert [R.half_of(d) for d in ("2024-01-06", "2024-06-30", "2024-07-06", "2026-11-01")] == \
        ["2024-01", "2024-01", "2024-07", "2026-07"]


def test_a_zero_stage_changes_nothing_and_a_real_one_keeps_the_sums():
    t = _table()
    same, _ = R.add_flat(t, "new", np.zeros(len(t)))
    before = t[[f"new_{h}" for h in R.HEADS]].to_numpy()
    assert np.array_equal(same, before)
    s = pd.Series(np.random.default_rng(1).normal(size=len(t)) * 0.2)
    s = (s - s.groupby(t.race_id).transform("mean")).to_numpy()
    moved, _ = R.add_flat(t, "new", s)
    assert np.abs(moved - before).max() > 0.001
    sums = pd.DataFrame(moved).groupby(t.race_id).sum() - pd.DataFrame(before).groupby(t.race_id).sum()
    assert np.abs(sums.to_numpy()).max() < 1e-8


def test_the_scores_must_cover_exactly_the_same_horses():
    t = _table()
    s = pd.Series(0.0, index=R._key(t))
    assert R.take(t, s[::-1], centred=True).shape == (len(t),)
    with pytest.raises(Exception, match="REGISTERED_STAGE_ROWS"):
        R.take(t, s.iloc[1:], centred=True)
    uneven = s.copy()
    uneven.iloc[0] = 1.0
    with pytest.raises(Exception, match="REGISTERED_STAGE_FIELD"):
        R.take(t, uneven, centred=True)


def test_verdict_needs_all_three_and_no_surface_harm():
    good = {m: {"ci95": [-0.02, -0.01]} for m in R.METRICS}
    flat = {m: {"ci95": [-0.02, 0.001]} for m in R.METRICS}
    bad = {**good, R.METRICS[2]: {"ci95": [0.001, 0.002]}}
    assert R.verdict(good, {"turf": good, "dirt": flat}) == "REMAINS"
    assert R.verdict({**good, R.METRICS[1]: {"ci95": [-0.1, 0.0]}}, {"turf": good, "dirt": good}) == "GONE"
    assert R.verdict(good, {"turf": good, "dirt": bad}) == "GONE"
