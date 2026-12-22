import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/relative_ability_full_20261103/run.py"
spec = importlib.util.spec_from_file_location("relative_ability_full_run", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
TARGET = "200803010101"


def fixture():
    records = [("200801010101", "2008-01-01", [1, 2, 3], ["A", "B", "C"], 1400),
               ("200802010101", "2008-02-01", [3, 1, 2], ["A", "B", "C"], 1600),
               (TARGET, "2008-03-01", [2, 3, 1], ["A", "B", "C"], 1600),
               ("200803010102", "2008-03-01", [3, 1, 2], ["A", "D", "E"], 1600),
               ("200804010101", "2008-04-01", [1, 2, 3], ["A", "B", "C"], 1600)]
    races, rh, rr = [], [], []
    for rid, date, orders, horses, distance in records:
        races.append(dict(race_id=rid, race_date=pd.Timestamp(date), distance=distance,
                          track_type="turf", race_class="1勝", venue_code="01"))
        for number, (horse, finish) in enumerate(zip(horses, orders), 1):
            rh.append(dict(race_id=rid, horse_id=horse, horse_number=number, entry_status="started",
                           jockey_id="J" + horse, trainer_id="T" + horse, jockey_weight=55.,
                           running_style="差し"))
            rr.append(dict(race_id=rid, horse_id=horse, finish_order=finish, result_status="finished",
                           last_3f=34. + finish, finish_time=pd.Timedelta(seconds=100 + finish),
                           finish_time_diff=pd.Timedelta(seconds=finish - 1), corner_orders=[finish]))
    frames = m.relative.Frames(pd.DataFrame(races), pd.DataFrame(rh), pd.DataFrame(rr))
    reference = frames.race_horses.loc[frames.race_horses.race_id.eq(TARGET),
                                      ["race_id", "horse_id", "horse_number"]].reset_index(drop=True)
    reference["race_date"], reference["field_size"] = "2008-03-01", 3
    return frames, reference


def additions(frames, reference):
    axes = m.relative.build_axes(frames, reference)
    frame = reference.merge(axes, on=m.models143.KEYS, validate="one_to_one", sort=False)
    return axes, m.relative.relative_features(frame)


def test_original_axis_definitions_and_exact_thirteen_column_contract():
    frames, ref = fixture()
    axes, extra = additions(frames, ref)
    np.testing.assert_allclose(axes.win_rate, [.5, .5, 0.])
    np.testing.assert_allclose(axes.recent_win_rate, [.5, .5, 0.])
    np.testing.assert_allclose(axes.place_rate, [.5, 1., .5])
    np.testing.assert_allclose(axes.show_rate, [1., 1., 1.])
    np.testing.assert_allclose(axes.dist_band_win_rate, [0., 1., 0.])
    np.testing.assert_allclose(extra.win_rate_vs_field, [.25, .25, -.5])
    assert list(extra) == m.models143.KEYS + m.relative.EXTRA
    assert len(m.FEATURES) == 90 and len(m.relative.EXTRA) == 13
    assert set(m.FEATURES) - set(m.base.FEATURES) == set(m.relative.EXTRA)


@pytest.mark.parametrize("scope", ["own", "co_runner", "same_day", "future"])
def test_current_same_day_future_results_and_times_cannot_change_target_axes(scope):
    frames, reference = fixture()
    expected_axes, expected_relative = additions(frames, reference)
    rr = frames.race_results.copy(deep=True)
    if scope in ("own", "co_runner"):
        mask = rr.race_id.eq(TARGET) & rr.horse_id.eq("A" if scope == "own" else "B")
    else:
        mask = rr.race_id.eq("200803010102" if scope == "same_day" else "200804010101")
    rr.loc[mask, "finish_order"] = 1
    rr.loc[mask, "last_3f"] = 99.
    rr.loc[mask, "finish_time"] = pd.Timedelta(seconds=999)
    rr.loc[mask, "finish_time_diff"] = pd.Timedelta(seconds=99)
    altered = m.relative.Frames(frames.races, frames.race_horses, rr)
    axes, relative = additions(altered, reference)
    pd.testing.assert_frame_equal(expected_axes, axes)
    pd.testing.assert_frame_equal(expected_relative, relative)


def test_target_result_placeholder_missingness_is_safe():
    frames, ref = fixture()
    expected_axes, expected_relative = additions(frames, ref)
    rr = frames.race_results.loc[~frames.race_results.race_id.eq(TARGET)].copy()
    frames = m.relative.Frames(frames.races, frames.race_horses, rr)
    axes, relative = additions(frames, ref)
    pd.testing.assert_frame_equal(expected_axes, axes)
    pd.testing.assert_frame_equal(expected_relative, relative)


def test_nan_loo_tie_rank_direction_and_incomplete_field_rejection():
    d = pd.DataFrame(dict(race_id=["a"] * 4, horse_id=list("ABCD"), horse_number=[1, 2, 3, 4], field_size=4))
    for col in m.relative.AXES:
        d[col] = [0., .5, .5, np.nan]
    out = m.relative.relative_features(d)
    np.testing.assert_allclose(out.win_rate_vs_field, [-.5, .25, .25, np.nan], equal_nan=True)
    np.testing.assert_allclose(out.rel_time_avg_field_rank, [1/3, 2.5/3, 2.5/3, np.nan], equal_nan=True)
    with pytest.raises(ValueError, match="complete started"):
        m.relative.relative_features(d.iloc[:-1])
    d.loc[:, m.relative.AXES] = np.nan
    d.loc[0, m.relative.AXES] = 1.
    out = m.relative.relative_features(d)
    assert out[m.relative.EXTRA[:11]].isna().all().all()


def test_stock_native_three_seed_and_existing_77_values_are_unchanged():
    m.assert_original_native()
    d = pd.DataFrame({c: [1., 2.] for c in m.base.NUM})
    for col in m.base.CAT:
        d[col] = ["x", "y"]
    original = d.copy(deep=True)
    for col in m.relative.EXTRA:
        d[col] = [.2, np.nan]
    maps = m.base.category_maps(original)
    old = m.base.design_matrix(original, maps)
    new = m.models143.design_matrix(d, maps, m.NUM)
    positions = list(range(len(m.base.NUM))) + list(range(len(m.NUM), len(m.FEATURES)))
    np.testing.assert_array_equal(old, new[:, positions])
    assert m.SEEDS == (1, 2, 3) and m.CONFIG["new_fits"] == 24 and m.CONFIG["bootstrap"]["family"] == 4
