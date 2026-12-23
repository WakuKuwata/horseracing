"""The joint estimate of past gaps: nothing recent is seen, and a rider's share is not booked on the horse."""

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import gap_split as G


def _run(rides, days, gap, **kw):
    """`rides`: per race a list of (horse, jockey)."""
    race = np.repeat(np.arange(len(rides)).astype(str), [len(r) for r in rides])
    day = np.repeat(np.array(days), [len(r) for r in rides])
    flat = [x for r in rides for x in r]
    ids = {"h": pd.Series([h for h, _ in flat]), "j": pd.Series([j for _, j in flat])}
    return G.estimate(ids, race, day, np.array(gap, float), **kw)


def test_only_races_a_week_old_are_used():
    rides = [[("a", "x"), ("b", "y")]] * 3
    out = _run(rides, [0, 6, 7], [1, -1, 9, -9, 5, -5])
    assert (out[:4] == 0).all() and out[4, 0] == pytest.approx(-out[5, 0]) and out[4, 0] > 0
    assert np.array_equal(out, _run(rides, [0, 6, 7], [1, -1, -3, 3, 0, 0]))


def test_a_race_without_a_gap_teaches_nothing():
    rides = [[("a", "x"), ("b", "y")]] * 2
    assert (_run(rides, [0, 30], [np.nan] * 2 + [0, 0]) == 0).all()


def test_a_rider_followed_by_the_market_on_every_horse_gets_the_share():
    """Rider x is always favoured, on a new horse each time; then rides against y, both on new horses."""
    rides = [[(f"a{i}", "x"), (f"b{i}", f"y{i}")] for i in range(200)] + [[("n1", "x"), ("n2", "z")]]
    out = _run(rides, list(range(0, 2010, 10)), [.4, -.4] * 201)
    assert out[-2, 1] > .1 and out[-2, 0] == 0


def test_rows_must_come_by_day():
    with pytest.raises(Exception, match="GAP_SPLIT_DAY_ORDER"):
        _run([[("a", "x")], [("a", "x")]], [5, 1], [0, 0])
