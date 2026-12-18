from unittest.mock import patch

import pandas as pd
import pytest

from scripts.stable_base2007 import build


def _rows(dates, values):
    return pd.DataFrame({"race_date": dates, "race_id": [f"r{i}" for i in range(len(dates))], "x": values})


def test_overlap_accepts_identical_later_rows():
    new = _rows(["2007-01-06", "2015-12-27", "2016-01-05", "2026-11-01"], [1.0, 2.0, 3.0, 4.0])
    original = _rows(["2016-01-05", "2026-11-01"], [3.0, 4.0]).assign(race_id=["r2", "r3"])
    assert build.overlap(new, original) == {"rows": 2, "earlier_rows": 2, "widened_int_to_float": []}


@pytest.mark.parametrize("change", [
    lambda o: o.assign(x=[3.0, 4.000000001]),
    lambda o: o.assign(x=o.x.astype("float32")),
    lambda o: o.iloc[::-1],
    lambda o: o.rename(columns={"x": "y"}),
    lambda o: o.iloc[:1],
])
def test_overlap_rejects_any_difference(change):
    new = _rows(["2015-12-27", "2016-01-05", "2026-11-01"], [2.0, 3.0, 4.0])
    original = change(_rows(["2016-01-05", "2026-11-01"], [3.0, 4.0]).assign(race_id=["r1", "r2"]))
    with pytest.raises((AssertionError, build.BuildError)):
        build.overlap(new, original)


def test_overlap_rejects_original_that_starts_earlier():
    new = _rows(["2015-12-27", "2016-01-05"], [2.0, 3.0])
    with pytest.raises(build.BuildError):
        build.overlap(new, new)


def test_ability_stage_moves_the_cut_only_during_the_call(tmp_path):
    seen = []

    def fake(long, morning, prices, output):
        seen.append((build.odds.TRAIN_START, long, morning, prices))

    with patch.object(build.ability, "prepare", fake):
        build.stage_ability(tmp_path / "ability")
    assert seen == [(2007, build.LONG, build.MORNING, build.PRICES)]
    assert build.odds.TRAIN_START == 2016


def test_coverage_counts_by_year():
    rows = _rows(["2007-01-06", "2007-02-01", "2016-01-05"], [None, 1.0, 2.0])
    assert build.coverage(rows, ["x"]) == {
        "2007": {"rows": 2, "races": 2, "x": 1}, "2016": {"rows": 1, "races": 1, "x": 1}}


def test_overlap_allows_only_listed_int_to_float_widening():
    new = _rows(["2007-01-06", "2016-01-05"], [None, 3.0])
    original = pd.DataFrame({"race_date": ["2016-01-05"], "race_id": ["r1"], "x": [3]})
    assert build.overlap(new, original, widened=("x",))["widened_int_to_float"] == ["x"]
    with pytest.raises(AssertionError):
        build.overlap(new, original, widened=())
    with pytest.raises(build.BuildError):
        build.overlap(_rows(["2007-01-06", "2016-01-05"], [1.0, None]),
                      pd.DataFrame({"race_date": ["2016-01-05"], "race_id": ["r1"], "x": [3]}), widened=("x",))
    with pytest.raises(AssertionError):
        build.overlap(_rows(["2007-01-06", "2016-01-05"], [None, 3.5]), original, widened=("x",))
